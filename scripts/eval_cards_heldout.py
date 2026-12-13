"""Export a fixed held-out sample for manual labeling and print aggregate metrics."""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import NamedTuple

import numpy as np

from messina_info.cards_demo import CARDS_THRESHOLD_ENV, DEFAULT_MIN_SCORE, CardIndex, load_cards, parse_min_score
from messina_info.config import PROJECT_ROOT, load_local_dotenv
from messina_info.embeddings import DEFAULT_EMBEDDING_MODEL, EMBEDDING_MODEL_ENV, SentenceTransformerEmbeddingProvider

if __package__:
    from .eval_cards_demo import load_thread_questions
else:
    from eval_cards_demo import load_thread_questions


DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_SIZE = 40
SEED = 42
MIN_QUESTION_LENGTH = 25
LABELS = ("correct", "wrong_card", "should_refuse", "missed_answer")


class EvaluationRow(NamedTuple):
    question: str
    top_1_card_id: str
    top_1_score: float
    top_2_card_id: str
    answered: str
    my_label: str = ""


def evaluate(
    index: CardIndex, questions: dict[str, str], min_score: float, *, sample_size: int = SAMPLE_SIZE,
) -> tuple[list[EvaluationRow], dict[str, tuple[str, int]]]:
    supporting_qids = {qid for card in index.cards for qid in card.supporting_message_ids}
    eligible = sorted(
        qid for qid, question in questions.items()
        if qid not in supporting_qids and len(question.strip()) >= MIN_QUESTION_LENGTH
    )
    if len(eligible) < sample_size:
        raise ValueError(f"Need {sample_size} eligible held-out questions; found {len(eligible)}.")
    heldout = Random(SEED).sample(eligible, sample_size)
    in_sample = sorted(supporting_qids & questions.keys())
    qids = heldout + in_sample
    ranked = index.search_many([questions[qid] for qid in qids], k=2)
    hits_by_qid = dict(zip(qids, ranked, strict=True))

    rows = []
    for qid in heldout:
        hits = hits_by_qid[qid]
        best = hits[0]
        rows.append(EvaluationRow(
            question=questions[qid],
            top_1_card_id=best.card.id,
            top_1_score=best.score,
            top_2_card_id=hits[1].card.id if len(hits) > 1 else "",
            answered="yes" if best.score >= min_score else "no",
        ))

    confusions = {}
    for card in index.cards:
        predicted = (
            hits_by_qid[qid][0].card.id
            for qid in set(card.supporting_message_ids) & questions.keys()
        )
        counts = Counter(card_id for card_id in predicted if card_id != card.id)
        confusions[card.id] = min(counts.items(), key=lambda pair: (-pair[1], pair[0]), default=("", 0))
    return rows, confusions


def write_csv(path: Path, rows: list[EvaluationRow]) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=path.parent, encoding="utf-8-sig", newline="", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(EvaluationRow._fields)
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def print_summary(rows: list[EvaluationRow], confusions: dict[str, tuple[str, int]], min_score: float) -> None:
    answered = sum(row.answered == "yes" for row in rows)
    print(f"Held-out answered at {min_score:g}: {answered}/{len(rows)} ({answered / len(rows):.1%})")
    scores = np.percentile([row.top_1_score for row in rows], [0, 25, 50, 75, 100])
    distribution = zip(("min", "p25", "median", "p75", "max"), scores, strict=True)
    print("Top-1 score distribution: " + ", ".join(f"{label}={score:.4f}" for label, score in distribution))
    print("In-sample top-1 confusions (expected, predicted, count):")
    for card_id, (predicted_id, count) in sorted(confusions.items()):
        print(f"{card_id!r}, {predicted_id!r}, {count}")


def main() -> None:
    load_local_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, epilog="my_label: " + " / ".join(LABELS))
    parser.add_argument("--min-score", type=parse_min_score, default=os.getenv(CARDS_THRESHOLD_ENV) or DEFAULT_MIN_SCORE)
    args = parser.parse_args()
    try:
        cards = load_cards(DATA_DIR / "cards_permesso_draft.jsonl")
        questions = load_thread_questions(DATA_DIR / "threads_permesso.jsonl")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")

    start = perf_counter()
    try:
        model = os.getenv(EMBEDDING_MODEL_ENV) or DEFAULT_EMBEDDING_MODEL
        index = CardIndex(cards, SentenceTransformerEmbeddingProvider(model))
        rows, confusions = evaluate(index, questions, args.min_score)
        write_csv(DATA_DIR / "cards_heldout.csv", rows)
    except (OSError, ValueError, RuntimeError) as exc:
        elapsed_ms = (perf_counter() - start) * 1000
        parser.exit(1, f"Held-out evaluation failed ({type(exc).__name__}); {elapsed_ms:.0f} ms; LLM calls: 0; errors: 1\n")
    print_summary(rows, confusions, args.min_score)
    print(f"Elapsed: {(perf_counter() - start) * 1000:.0f} ms; LLM calls: 0; errors: 0")


if __name__ == "__main__":
    main()
