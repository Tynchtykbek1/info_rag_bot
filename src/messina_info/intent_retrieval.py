"""Rank intent examples with symmetric E5 embeddings and BM25."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .cards_demo import cached_embeddings
from .embeddings import EmbeddingProvider, normalize_vectors, prepare_e5_queries
from .intents import DATA_DIR, Intent


RRF_K = 60
TOP_EXAMPLE_BONUS = 0.1
TITLE_WEIGHT = 0.1
DEFAULT_INTENT_LIMIT = 5
_WORDS = re.compile(r"[^\W_]+")


def _tokens(text: str) -> list[str]:
    return _WORDS.findall(text.casefold().replace("ё", "е"))


class BM25:
    def __init__(self, texts: Sequence[str]) -> None:
        counts = [Counter(_tokens(text)) for text in texts]
        mean_length = sum(sum(doc.values()) for doc in counts) / len(counts) or 1
        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        k1, b = 1.5, 0.75
        for index, doc in enumerate(counts):
            normalizer = k1 * (1 - b + b * sum(doc.values()) / mean_length)
            for token, count in doc.items():
                postings[token].append((index, count * (k1 + 1) / (count + normalizer)))
        self.postings = postings
        self.idf = {token: math.log1p((len(counts) - len(rows) + .5) / (len(rows) + .5))
                    for token, rows in postings.items()}

    def rank(self, question: str) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for token in dict.fromkeys(_tokens(question)):
            for index, weight in self.postings.get(token, ()):
                scores[index] += self.idf[token] * weight
        return sorted(scores, key=lambda index: (-scores[index], index))


def reciprocal_rank_fusion(*rankings: Sequence[int], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1 / (k + rank)
    return dict(scores)


@dataclass(frozen=True)
class IntentHit:
    intent: Intent
    score: float


def aggregate_intents(
    intents: Sequence[Intent], owners: Sequence[int], scores: Mapping[int, float], *, k: int = DEFAULT_INTENT_LIMIT,
) -> tuple[IntentHit, ...]:
    by_intent: dict[int, list[float]] = defaultdict(list)
    for index, score in scores.items():
        by_intent[owners[index]].append(score)
    hits = []
    for owner, values in by_intent.items():
        top = sorted(values, reverse=True)[:3]
        hits.append(IntentHit(intents[owner], top[0] + TOP_EXAMPLE_BONUS * sum(top) / len(top)))
    return tuple(sorted(hits, key=lambda hit: (-hit.score, hit.intent.intent_id))[:k])


@dataclass(frozen=True)
class IntentRankings:
    rankings: dict[str, tuple[IntentHit, ...]]
    stage_seconds: dict[str, float]


class IntentIndex:
    def __init__(
        self, intents: Sequence[Intent], embedder: EmbeddingProvider, *,
        cache_dir: Path = DATA_DIR / "intent_embeddings",
    ) -> None:
        if not intents:
            raise ValueError("Intent index requires at least one intent")
        self.intents = tuple(intents)
        self._embedder = embedder
        examples = [example for intent in self.intents for example in intent.examples]
        self._owners = np.array([i for i, intent in enumerate(self.intents) for _ in intent.examples])
        titles = [intent.title for intent in self.intents]
        vectors = cached_embeddings(
            prepare_e5_queries(examples + titles), embedder, cache_dir, namespace="intents-e5-v1",
        )
        self._examples, self._titles = vectors[:len(examples)], vectors[len(examples):]
        self._bm25 = BM25(examples)

    def rank(
        self, question: str, *, include_baselines: bool = True, k: int = DEFAULT_INTENT_LIMIT,
    ) -> IntentRankings:
        start = perf_counter()
        vector, = normalize_vectors(self._embedder.encode(prepare_e5_queries([question])), expected_rows=1)
        cosine = (1 - TITLE_WEIGHT) * (self._examples @ vector)
        cosine += TITLE_WEIGHT * (self._titles @ vector)[self._owners]
        dense = np.argsort(-cosine, kind="stable").tolist()
        dense_end = perf_counter()
        bm25 = self._bm25.rank(question)
        bm25_end = perf_counter()

        rankings = {"hybrid": self._fused_intents(dense, bm25, k=k)}
        hybrid_end = perf_counter()
        timings = {
            "dense_rank": dense_end - start, "bm25_rank": bm25_end - dense_end,
            "hybrid_fusion": hybrid_end - bm25_end,
        }
        if include_baselines:
            for mode, ranking in (("dense", dense), ("bm25", bm25)):
                start = perf_counter()
                rankings[mode] = self._fused_intents(ranking, k=k)
                timings[f"{mode}_aggregation"] = perf_counter() - start
        return IntentRankings(rankings, timings)

    def max_cosine(self, question: str) -> dict[str, float]:
        """Best example cosine per intent: an absolute relevance signal.

        Hybrid scores are rank-based (the top hit is always near 1), so they
        cannot tell an off-topic question from a real match.
        """
        vector, = normalize_vectors(self._embedder.encode(prepare_e5_queries([question])), expected_rows=1)
        cosine = self._examples @ vector
        best: dict[str, float] = {}
        for owner, value in zip(self._owners.tolist(), cosine.tolist()):
            intent_id = self.intents[owner].intent_id
            best[intent_id] = max(best.get(intent_id, -1.0), value)
        return best

    def _fused_intents(self, *rankings: Sequence[int], k: int) -> tuple[IntentHit, ...]:
        maximum = len(rankings) * (1 + TOP_EXAMPLE_BONUS) / (RRF_K + 1)
        scores = {index: score / maximum for index, score in reciprocal_rank_fusion(*rankings).items()}
        return aggregate_intents(self.intents, self._owners, scores, k=k)
