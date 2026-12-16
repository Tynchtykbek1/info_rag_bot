"""Offline evaluation of card (intent) retrieval: does the search put the right card first?

No LLM and no network calls: only the local embedding model (cached on disk) and BM25.
Question texts are never printed; the report holds counts and intent ids only.

Gold labels come from the earlier selector experiments (Claude labels, not yet verified by
the owner). They were made against the permesso + scholarship catalogues, so that is the
default catalogue here: a "none" label may be answerable by a card added later.

Splits:
  tune  - used to choose methods and thresholds (step2_dev, held-out threads)
  check - looked at only to confirm a choice made on tune (step2_test, step2_test2)
  build - scholarship dev questions that were used while writing the cards (optimistic)

Usage (CMD, project folder, .venv active):
    python scripts\\eval_card_retrieval.py
    python scripts\\eval_card_retrieval.py --methods hybrid dense bm25 --out .eval-results\\card-retrieval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data"
WORK = DATA / "sch_work"
NONE = "none"


@dataclass(frozen=True)
class Case:
    split: str
    source: str
    question: str
    gold: tuple[str, ...]  # ("none",) when no card should answer

    @property
    def answerable(self) -> bool:
        return self.gold != (NONE,)


# (split, source name, questions jsonl, gold file or None when the jsonl holds intent_id)
DEFAULT_CATALOGUES = (DATA / "intents_permesso_v1.jsonl", DATA / "intents_scholarship_v1.jsonl")
DATASETS = (
    ("tune", "step2_dev", WORK / "step2_dev.jsonl", WORK / "step2_dev_gold.txt"),
    ("tune", "holdout_threads", DATA / "sch_holdout_threads.jsonl", WORK / "holdout_gold.txt"),
    ("check", "step2_test", WORK / "step2_test.jsonl", WORK / "step2_test_gold.txt"),
    ("check", "step2_test2", WORK / "step2_test2.jsonl", WORK / "step2_test2_gold.txt"),
    ("build", "scholarship_dev", DATA / "intents_scholarship_dev.jsonl", None),
)
# Real group questions with chat slang, labelled against all four catalogues before any run.
SLANG_DATASET = ("slang", "slang_test", WORK / "slang_test.jsonl", WORK / "slang_test_gold.txt")
ALL_CATALOGUES = DEFAULT_CATALOGUES + (DATA / "intents_contacts_v1.jsonl", DATA / "intents_gaps_v1.jsonl")


def read_gold(path: Path) -> dict[int, tuple[str, ...]]:
    gold: dict[int, tuple[str, ...]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            number, *labels = line.split()
            if not labels:
                raise ValueError(f"{path.name}: row {number} has no label")
            gold[int(number)] = tuple(labels)
    return gold


# Cards merged into another card (2026-12-16 duplicate clean-up): gold labels follow the merge.
ALIASES = {
    "contacts_questura": "questura_open_contact", "gap_questura_address": "questura_open_contact",
    "contacts_ersu": "sch_ersu_office_contact", "gap_ersu_office": "sch_ersu_office_contact",
    "gap_photo_3x4": "photo_copies",
    # 2026-12-16 neighbour merge: cards the search confused became one broader card.
    **dict.fromkeys(("fingerprints_late_few_days", "fingerprints_missed", "fingerprints_earlier",
                     "fingerprints_reschedule"), "fingerprints_date_change"),
    **dict.fromkeys(("docs_first_time", "docs_renewal"), "docs_permit"),
    "pickup_before_date": "pickup_days_time",
    **dict.fromkeys(("sch_how_to_apply", "sch_deadlines", "sch_missed_deadline"), "sch_apply_deadlines"),
}


def _resolve(labels: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ALIASES.get(label, label) for label in labels))


def load_cases(datasets: Iterable[tuple[str, str, Path, Path | None]] = DATASETS) -> list[Case]:
    cases: list[Case] = []
    for split, source, questions_path, gold_path in datasets:
        rows = [json.loads(line) for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if gold_path is None:
            cases += [Case(split, source, row["question"], _resolve((row["intent_id"],))) for row in rows]
            continue
        gold = read_gold(gold_path)
        if sorted(gold) != list(range(len(rows))):
            raise ValueError(f"{gold_path.name}: labels do not match {len(rows)} questions")
        cases += [Case(split, source, row["question"], _resolve(gold[i])) for i, row in enumerate(rows)]
    return cases


# A method maps a question to ranked (intent_id, score) pairs and a confidence for the top hit.
Ranked = tuple[list[tuple[str, float]], float]
Method = Callable[[str], Ranked]


@dataclass
class Row:
    gold: tuple[str, ...]
    ranked: list[str]
    confidence: float

    @property
    def answerable(self) -> bool:
        return self.gold != (NONE,)

    def rank_of_gold(self) -> int | None:
        for position, intent_id in enumerate(self.ranked, 1):
            if intent_id in self.gold:
                return position
        return None


def ranking_metrics(rows: Sequence[Row], ks: Sequence[int] = (1, 3, 5, 8)) -> dict[str, float | int]:
    answerable = [row for row in rows if row.answerable]
    result: dict[str, float | int] = {"cases": len(rows), "answerable": len(answerable)}
    if not answerable:
        return result
    ranks = [row.rank_of_gold() for row in answerable]
    for k in ks:
        result[f"recall@{k}"] = round(sum(r is not None and r <= k for r in ranks) / len(answerable), 3)
    result["mrr"] = round(sum(1 / r for r in ranks if r is not None) / len(answerable), 3)
    return result


def operating_point(rows: Sequence[Row], threshold: float) -> dict[str, float | int]:
    """Answer with the top card only when confidence >= threshold."""
    answered = [row for row in rows if row.ranked and row.confidence >= threshold]
    correct = sum(row.ranked[0] in row.gold for row in answered)
    wrong = len(answered) - correct
    answerable = sum(row.answerable for row in rows) or 1
    return {
        "threshold": round(threshold, 4), "answered": len(answered), "correct": correct, "wrong": wrong,
        "wrong_share_of_answers": round(wrong / len(answered), 3) if answered else 0.0,
        "coverage_of_answerable": round(correct / answerable, 3),
    }


def best_threshold(rows: Sequence[Row], max_wrong_share: float) -> dict[str, float | int] | None:
    """Lowest threshold (most coverage) whose wrong share of answers stays within the limit."""
    best = None
    for threshold in sorted({row.confidence for row in rows}):
        point = operating_point(rows, threshold)
        if point["answered"] and point["wrong_share_of_answers"] <= max_wrong_share:
            if best is None or point["correct"] > best["correct"]:
                best = point
    return best


def evaluate(method: Method, cases: Sequence[Case]) -> dict[str, list[Row]]:
    by_split: dict[str, list[Row]] = {}
    for case in cases:
        ranked, confidence = method(case.question)
        by_split.setdefault(case.split, []).append(Row(case.gold, [i for i, _ in ranked], confidence))
    return by_split


def report(name: str, by_split: dict[str, list[Row]], max_wrong_share: float) -> dict[str, object]:
    out: dict[str, object] = {"method": name}
    for split, rows in by_split.items():
        out[split] = ranking_metrics(rows)
    tune = by_split.get("tune", [])
    chosen = best_threshold(tune, max_wrong_share) if tune else None
    out["gate_chosen_on_tune"] = chosen
    if chosen is not None:
        out["gate_applied"] = {split: operating_point(rows, float(chosen["threshold"]))
                               for split, rows in by_split.items()}
    return out


# ----------------------------------------------------------------- methods ---

def production_method(intents, embedder, method: str) -> Method:
    """The bot's own IntentIndex with the given fusion method; confidence = top score."""
    from messina_info.intent_retrieval import IntentIndex

    index = IntentIndex(intents, embedder, method=method)

    def run(question: str) -> Ranked:
        hits = index.rank(question, include_baselines=False, k=8).rankings["hybrid"]
        ranked = [(hit.intent.intent_id, hit.score) for hit in hits]
        return ranked, ranked[0][1] if ranked else 0.0
    return run


def margin_gate(rows: Sequence[Row], ranked_scores: Sequence[list[float]], max_wrong_share: float):
    """Best (min_score, min_margin) on these rows, as TopOneSelector applies them."""
    best = None
    tops = sorted({round(s[0], 3) for s in ranked_scores})
    for min_score in tops:
        for min_margin in (0, .01, .02, .03, .04, .06, .08, .1):
            answered = correct = 0
            for row, scores in zip(rows, ranked_scores):
                second = scores[1] if len(scores) > 1 else 0.0
                if scores[0] >= min_score and scores[0] - second >= min_margin:
                    answered += 1
                    correct += row.ranked[0] in row.gold
            if answered and (answered - correct) / answered <= max_wrong_share:
                if best is None or correct > best[2]:
                    best = (min_score, min_margin, correct, answered)
    return best


def baseline_methods(intents, embedder) -> dict[str, Method]:
    from messina_info.intent_retrieval import IntentIndex

    index = IntentIndex(intents, embedder)

    def from_mode(mode: str, gate: str) -> Method:
        def run(question: str) -> Ranked:
            hits = index.rank(question, include_baselines=mode != "hybrid", k=8).rankings[mode]
            ranked = [(hit.intent.intent_id, hit.score) for hit in hits]
            if gate == "score":
                confidence = ranked[0][1] if ranked else 0.0
            else:
                cosine = index.max_cosine(question)
                confidence = cosine.get(ranked[0][0], 0.0) if ranked else 0.0
            return ranked, confidence
        return run

    def dense_cosine(question: str) -> Ranked:
        best = index.max_cosine(question)
        ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:8]
        return ranked, ranked[0][1]

    return {
        "hybrid": from_mode("hybrid", "score"),
        "hybrid+cosgate": from_mode("hybrid", "cosine"),
        "dense": from_mode("dense", "score"),
        "bm25": from_mode("bm25", "score"),
        "dense_maxcos": dense_cosine,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalogues", type=Path, nargs="+", default=list(DEFAULT_CATALOGUES))
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--max-wrong-share", type=float, default=0.05)
    parser.add_argument("--embedding-model", default=None, help="default: MESSINA_EMBEDDING_MODEL or e5-small")
    parser.add_argument("--production", choices=("rrf", "sum"), default=None,
                        help="evaluate only the bot's IntentIndex with this method")
    parser.add_argument("--slang", action="store_true",
                        help="evaluate only the slang set, against all four catalogues")
    parser.add_argument("--out", type=Path, default=ROOT / ".eval-results" / "card-retrieval.json")
    args = parser.parse_args(argv)
    if args.slang:
        args.catalogues = list(ALL_CATALOGUES)

    from messina_info.embeddings import SentenceTransformerEmbeddingProvider
    from messina_info.intents import load_catalogues

    intents = load_catalogues(args.catalogues)
    known = {intent.intent_id for intent in intents}
    cases = load_cases([SLANG_DATASET] if args.slang else DATASETS)
    unknown = {g for case in cases for g in case.gold if g != NONE and g not in known}
    if unknown:
        raise SystemExit(f"gold labels not in the catalogue: {sorted(unknown)}")
    embedder = SentenceTransformerEmbeddingProvider(args.embedding_model)
    if args.production:
        methods = {f"bot:{args.production}:{embedder.model_name}": production_method(intents, embedder, args.production)}
    else:
        methods = baseline_methods(intents, embedder)
    names = args.methods or list(methods)
    results = [report(name, evaluate(methods[name], cases), args.max_wrong_share) for name in names]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(results)


def print_table(results: Sequence[dict[str, object]]) -> None:
    print(f"{'method':<16} {'split':<6} {'n':>4} {'ans':>4} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'R@8':>6} {'MRR':>6}"
          f"  | gate: answered wrong  wrong% coverage")
    for result in results:
        gates = result.get("gate_applied") or {}
        for split in ("tune", "check", "build", "slang"):
            m = result.get(split)
            if not m:
                continue
            g = gates.get(split)
            gate = (f"{g['answered']:>4} {g['wrong']:>4} {g['wrong_share_of_answers']:>7.1%} "
                    f"{g['coverage_of_answerable']:>7.1%}") if g else "  no threshold meets the limit"
            print(f"{result['method']:<16} {split:<6} {m['cases']:>4} {m['answerable']:>4} "
                  f"{m['recall@1']:>6.1%} {m['recall@3']:>6.1%} {m['recall@5']:>6.1%} {m['recall@8']:>6.1%} "
                  f"{m['mrr']:>6.3f}  | {gate}")


if __name__ == "__main__":
    main()
