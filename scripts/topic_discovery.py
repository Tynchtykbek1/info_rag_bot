"""Discover group topics and compare them with the channel's language sections.

Average-linkage clustering can require several GB of memory for large exports.
The embedding cache and detailed reports are written under the ignored data directory.
"""

from __future__ import annotations

import argparse
import html
import inspect
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from messina_info.cards_demo import cached_embeddings
from messina_info.embeddings import SentenceTransformerEmbeddingProvider, prepare_e5_queries
from messina_info.ingestion import load_telegram_export
from messina_info.intent_demo import normalize_question
from messina_info.intents import DATA_DIR
from messina_info.segmentation import split_language_sections

if __package__:
    from .analyze_group_questions import categorize, is_question, load_messages
    from .eval_intents import _write_csv
    from .extract_threads import anonymized_text, author_pattern
else:
    from analyze_group_questions import categorize, is_question, load_messages
    from eval_intents import _write_csv
    from extract_threads import anonymized_text, author_pattern


SEED = 2026
COVERAGE_COSINE = 0.85
TOP_CLUSTERS = 60
RECENT_CONSOLE_LIMIT = 10
WORDS = re.compile(r"[^\W\d_]{2,}")
MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]])")


@dataclass(frozen=True)
class Question:
    year: int
    text: str


@dataclass(frozen=True)
class ChannelSection:
    post_index: int
    year: int
    text: str


@dataclass(frozen=True)
class Cluster:
    cluster_id: int
    members: list[int]
    years: Counter[int]
    match_years: Counter[int]
    coverage: float
    median_similarity: float | None

    @property
    def size(self) -> int:
        return len(self.members)


def read_questions(path: Path) -> list[Question]:
    messages = load_messages(path, include_raw=True)
    authors = author_pattern([message["raw"] for message in messages])
    questions = []
    seen: set[str] = set()
    for message in messages:
        text = anonymized_text(message["raw"], authors)
        if not is_question(text, 15, 400) or categorize(text)[0] != "info":
            continue
        normalized = normalize_question(text)
        if normalized not in seen:
            seen.add(normalized)
            questions.append(Question(date.fromisoformat(message["date"]).year, text))
    return questions


def read_channel(path: Path) -> tuple[int, list[ChannelSection]]:
    posts = load_telegram_export(path).messages
    sections = [
        ChannelSection(index, post.date.year, section.text)
        for index, post in enumerate(posts)
        for section in split_language_sections(post.text)
    ]
    return len(posts), sections


def spherical_kmeans(vectors: np.ndarray, k: int) -> np.ndarray:
    """Assign unit vectors by cosine similarity and normalize the updated centers."""
    if k >= len(vectors):
        return np.arange(len(vectors))
    randomizer = np.random.default_rng(SEED)
    centers = vectors[randomizer.choice(len(vectors), size=k, replace=False)].copy()
    labels = np.full(len(vectors), -1)
    for _ in range(100):
        similarities = vectors @ centers.T
        next_labels = np.argmax(similarities, axis=1)
        if np.array_equal(labels, next_labels):
            break
        labels = next_labels
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, vectors)
        norms = np.linalg.norm(sums, axis=1)
        valid = norms > 0
        centers[valid] = sums[valid] / norms[valid, None]
        empty = np.flatnonzero(np.bincount(labels, minlength=k) == 0)
        if empty.size:
            nearest_scores = similarities[np.arange(len(vectors)), labels]
            farthest = np.argsort(nearest_scores, kind="stable")[:len(empty)]
            centers[empty] = vectors[farthest]
    return labels


def cluster_vectors(vectors: np.ndarray, distance_threshold: float, k: int) -> tuple[np.ndarray, str]:
    try:
        from sklearn.cluster import AgglomerativeClustering
    except ModuleNotFoundError as exc:
        if exc.name != "sklearn":
            raise
        return spherical_kmeans(vectors, k), f"NumPy spherical k-means (scikit-learn unavailable, k={k})"

    method = ("scikit-learn agglomerative clustering (installed, average linkage, "
              f"cosine distance threshold {distance_threshold:g})")
    if len(vectors) < 2:
        return np.arange(len(vectors)), method
    # Older scikit-learn releases called the distance parameter affinity.
    parameter = "metric" if "metric" in inspect.signature(AgglomerativeClustering).parameters else "affinity"
    estimator = AgglomerativeClustering(
        n_clusters=None, linkage="average", distance_threshold=distance_threshold, **{parameter: "cosine"},
    )
    return estimator.fit_predict(vectors), method


def best_channel_matches(questions: np.ndarray, sections: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.empty(len(questions), dtype=np.float32)
    matches = np.empty(len(questions), dtype=np.intp)
    for start in range(0, len(questions), 1024):
        similarities = questions[start:start + 1024] @ sections.T
        rows = np.arange(len(similarities))
        best = similarities.argmax(axis=1)
        matches[start:start + len(rows)] = best
        scores[start:start + len(rows)] = np.clip(similarities[rows, best], -1, 1)
    return scores, matches


def summarize_clusters(
    questions: Sequence[Question], labels: np.ndarray, scores: np.ndarray | None, match_years: Sequence[int],
) -> list[Cluster]:
    groups: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[int(label)].append(index)
    # Assign report IDs by descending size and break ties by first input position.
    ordered = sorted(groups.values(), key=lambda indices: (-len(indices), indices[0]))
    clusters = []
    for cluster_id, members in enumerate(ordered, 1):
        values = scores[members] if scores is not None else None
        clusters.append(Cluster(
            cluster_id, members, Counter(questions[i].year for i in members),
            Counter(match_years[i] for i in members) if match_years else Counter(),
            float(np.mean(values >= COVERAGE_COSINE)) if values is not None else 0.0,
            float(np.median(values)) if values is not None else None,
        ))
    return clusters


def top_keywords(questions: Sequence[Question], clusters: Sequence[Cluster]) -> list[list[str]]:
    documents = [Counter(WORDS.findall(normalize_question(question.text))) for question in questions]
    frequency = Counter(word for document in documents for word in document)
    inverse_frequency = {word: math.log((1 + len(documents)) / (1 + count)) + 1 for word, count in frequency.items()}
    results = []
    for cluster in clusters:
        combined: Counter[str] = Counter()
        for index in cluster.members:
            weights = {word: count * inverse_frequency[word] for word, count in documents[index].items()}
            norm = math.sqrt(sum(weight**2 for weight in weights.values()))
            for word, weight in weights.items():
                combined[word] += weight / norm
        results.append(sorted(combined, key=lambda word: (-combined[word], word))[:8])
    return results


def aggregate_lines(total: int, clusters: Sequence[Cluster], method: str, used_posts: int, post_count: int) -> list[str]:
    concentration = [sum(cluster.size for cluster in clusters[:limit]) / max(total, 1) for limit in (10, 30, 60)]
    return [
        f"Clustering method · {method}",
        f"Questions={total} · clusters={len(clusters)}",
        "Share in largest clusters · " + " · ".join(f"top {n}={share:.2%}" for n, share in zip((10, 30, 60), concentration)),
        f"Channel posts with at least one best match={used_posts}/{post_count}",
    ]


def table(clusters: Sequence[Cluster], total: int) -> list[str]:
    rows = [
        "| cluster_id | size | share | channel_coverage | median_best_similarity |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for cluster in clusters:
        median = f"{cluster.median_similarity:.3f}" if cluster.median_similarity is not None else "n/a"
        rows.append(f"| {cluster.cluster_id} | {cluster.size} | {cluster.size / total:.2%} | {cluster.coverage:.2%} | {median} |")
    return rows


def write_reports(
    data_dir: Path, questions: Sequence[Question], clusters: Sequence[Cluster],
    recent: Sequence[Cluster], summary: Sequence[str],
) -> None:
    top = clusters[:TOP_CLUSTERS]
    randomizer = random.Random(SEED)
    lines = ["# Topic discovery", "", *(f"- {line}" for line in summary), "",
             "Channel coverage counts best section matches with cosine similarity ≥ 0.85. "
             "Best-match publication years count all matched questions. "
             "Duplicates keep the first occurrence in export order.",
             "", "## Largest clusters", "", *table(top, len(questions)),
             "", "## Clusters with a majority of questions from 2026", "", *table(recent, len(questions)),
             "", "## Cluster details"]
    for cluster, keywords in zip(top, top_keywords(questions, top)):
        years = ", ".join(f"{year} ({count})" for year, count in sorted(cluster.years.items()))
        match_years = ", ".join(f"{year} ({count})" for year, count in sorted(cluster.match_years.items()))
        lines.extend([
            "", f"### Cluster {cluster.cluster_id}", "",
            f"- Questions by year · {years}",
            f"- Best-match publication years · {match_years or 'n/a'}",
            f"- TF-IDF keywords · {', '.join(keywords) or 'n/a'}", "", "Example questions", "",
        ])
        for index in randomizer.sample(cluster.members, min(5, cluster.size)):
            text = MARKDOWN_SPECIAL.sub(r"\\\1", html.escape(questions[index].text, quote=False))
            lines.append(f"- {text}")

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "topic_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_csv(data_dir / "topic_clusters.csv", ["cluster_id", "year", "redacted_question"], [
        [str(cluster.cluster_id), str(questions[index].year), questions[index].text]
        for cluster in clusters for index in cluster.members
    ])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, default=DATA_DIR / "group_result.json")
    parser.add_argument("--channel", type=Path, default=DATA_DIR / "channel_data" / "result.json")
    parser.add_argument("--distance-threshold", type=float, default=0.25, help="agglomerative cosine distance cutoff")
    parser.add_argument("--k", type=int, default=80, help="clusters requested for the NumPy fallback")
    args = parser.parse_args(argv)
    if not 0 <= args.distance_threshold <= 2:
        parser.error("--distance-threshold must be a cosine distance between 0 and 2")
    if args.k < 1:
        parser.error("--k must be positive")

    try:
        questions = read_questions(args.group)
        post_count, sections = read_channel(args.channel)
        scores, match_years, used_posts = None, [], 0
        labels, method = np.empty(0, dtype=np.intp), "none (no eligible questions)"
        if questions:
            embedder = SentenceTransformerEmbeddingProvider()
            cache = DATA_DIR / "topic_embeddings"
            question_vectors = cached_embeddings(
                prepare_e5_queries([question.text for question in questions]), embedder, cache, namespace="topic-questions-v1",
            )
            labels, method = cluster_vectors(question_vectors, args.distance_threshold, args.k)
            if sections:
                section_vectors = cached_embeddings(
                    prepare_e5_queries([section.text for section in sections]), embedder, cache, namespace="topic-sections-v1",
                )
                scores, matches = best_channel_matches(question_vectors, section_vectors)
                match_years = [sections[index].year for index in matches]
                used_posts = len({sections[index].post_index for index in matches})
        clusters = summarize_clusters(questions, labels, scores, match_years)
        recent = [cluster for cluster in clusters if cluster.years[2026] * 2 > cluster.size]
        summary = aggregate_lines(len(questions), clusters, method, used_posts, post_count)
        write_reports(DATA_DIR, questions, clusters, recent, summary)
    except Exception as exc:
        # Export parsing and library errors can include private input values.
        parser.exit(1, f"Topic discovery failed ({type(exc).__name__}).\n")

    print("\n".join([
        *summary, "", "Largest clusters", *table(clusters[:TOP_CLUSTERS], len(questions)), "",
        f"2026-majority clusters · showing {min(len(recent), RECENT_CONSOLE_LIMIT)} of {len(recent)}",
        *table(recent[:RECENT_CONSOLE_LIMIT], len(questions)),
    ]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
