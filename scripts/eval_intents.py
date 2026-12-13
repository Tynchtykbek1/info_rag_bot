"""Evaluate intent retrieval and selection without printing question text."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from messina_info.config import PROJECT_ROOT, load_local_dotenv
from messina_info.embeddings import DEFAULT_EMBEDDING_MODEL, EMBEDDING_MODEL_ENV, SentenceTransformerEmbeddingProvider
from messina_info.intent_demo import (
    DEFAULT_INTENT_GEMINI_MODEL, DEFAULT_LLM_CANDIDATES, DEFAULT_MIN_MARGIN, DEFAULT_MIN_SCORE,
    Decision, IntentSelectionError, IntentSelector, LLMSelector, ProviderTiming, TopOneSelector,
    normalize_question, parse_threshold,
)
from messina_info.intent_retrieval import DEFAULT_INTENT_LIMIT, IntentHit, IntentIndex
from messina_info.intents import DATA_DIR, DEFAULT_INTENTS_PATH, load_intents


OUT_OF_SCOPE = PROJECT_ROOT / "eval" / "intent_out_of_scope.jsonl"
RANKERS = ("dense", "bm25", "hybrid")
HYBRID_RECALL_CUTOFFS = (1, 3, 5, 8)
HYBRID_STAGES = ("dense_rank", "bm25_rank", "hybrid_fusion")
TOP_TWO_MARGIN = 0.06
REFUSAL_LABELS = {"should_refuse", "correct_refusal"}
GOLD_OUTCOMES = ("correct", "wrongly_answered", "wrong_intent", "wrongly_refused", "cache_miss")


def _load_jsonl(path: Path, *fields: str) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"{path.name}:{number}: invalid JSON") from None
            if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                               for key in fields):
                raise ValueError(f"{path.name}:{number}: missing or invalid required fields")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path.name}: empty dataset")
    return rows


def _metric(correct: int, total: int) -> str:
    return f"{correct}/{total} ({correct / total:.1%})" if total else "0/0 (n/a)"


def _print_llm_group(group: str, valid: int, total: int) -> None:
    failed = total - valid
    invalid = " INVALID RUN" if failed * 20 > total else ""
    print(f"{group} llm valid={valid} failed={failed} ({_metric(failed, total)} failed){invalid}")


def _gold_outcome(decision: Decision, gold: str, alternate: str) -> str:
    if decision.kind == "answer":
        prediction, = decision.intent_ids
    else:
        prediction = decision.kind if decision.kind in {"none", "clarify"} else None
    if prediction == gold or (alternate and prediction == alternate):
        return "correct"
    if decision.kind == "none":
        return "wrongly_refused"
    if decision.kind in {"answer", "multi"} and gold in {"none", "clarify"}:
        return "wrongly_answered"
    return "wrong_intent"


def _load_csv(path: Path, fields: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not fields <= set(reader.fieldnames or ()):
            raise ValueError(f"{path.name}: missing required columns")
        return list(reader)


class IntentEvaluation:
    def __init__(self, index: IntentIndex, selectors: Mapping[str, IntentSelector]) -> None:
        self.index = index
        self.selectors = selectors
        self.latencies: dict[str, list[float]] = defaultdict(list)
        self.llm_waits: list[float] = []
        self.llm_calls: list[float] = []
        self.llm_end_to_end: list[float] = []

    def classify(
        self, question: str, *, baselines: bool = False, k: int = DEFAULT_INTENT_LIMIT, cache_only: bool = False,
    ) -> tuple[dict[str, tuple[IntentHit, ...]], dict[str, Decision | None]]:
        limits = {name: (selector.candidate_limit if isinstance(selector, LLMSelector) else DEFAULT_INTENT_LIMIT)
                  for name, selector in self.selectors.items()}
        result = self.index.rank(question, include_baselines=baselines, k=max([k, *limits.values()]))
        for stage, seconds in result.stage_seconds.items():
            self.latencies[stage].append(seconds)
        decisions: dict[str, Decision | None] = {}
        for name, selector in self.selectors.items():
            hits = result.rankings["hybrid"][:limits[name]]
            if not isinstance(selector, LLMSelector):
                start = perf_counter()
                decisions[name] = selector.select(question, hits)
                self.latencies[f"{name}_selection"].append(perf_counter() - start)
                continue

            attempts: list[ProviderTiming] = []
            try:
                decisions[name] = selector.select_strict(question, hits, cache_only=cache_only,
                                                        on_attempt=attempts.append)
            except IntentSelectionError:
                decisions[name] = None
            self.llm_waits.extend(attempt.wait_seconds for attempt in attempts)
            if decisions[name] is not None and len(attempts) == 1:
                call_seconds = attempts[0].call_seconds
                retrieval_seconds = sum(result.stage_seconds.get(stage, 0.0) for stage in HYBRID_STAGES)
                self.llm_calls.append(call_seconds)
                self.llm_end_to_end.append(retrieval_seconds + call_seconds)
        return result.rankings, decisions

    def dev(self, cases: Sequence[dict[str, str]]) -> None:
        successes = Counter()
        valid = Counter()
        confusions = {name: Counter() for name in (*RANKERS, *self.selectors)}
        dev_counts = Counter(row["intent_id"] for row in cases)
        hybrid_correct_by_intent = Counter()
        top_two_acceptable = top_two_with_margin = top_two_close = 0
        for row in cases:
            expected = row["intent_id"]
            rankings, decisions = self.classify(row["question"], baselines=True, k=max(HYBRID_RECALL_CUTOFFS))
            for mode, hits in rankings.items():
                ids = [hit.intent.intent_id for hit in hits]
                cutoffs = HYBRID_RECALL_CUTOFFS if mode == "hybrid" else (1, 3)
                for cutoff in cutoffs:
                    successes[mode, cutoff] += expected in ids[:cutoff]
                if ids and ids[0] != expected:
                    confusions[mode][expected, ids[0]] += 1
                if mode == "hybrid":
                    hybrid_correct_by_intent[expected] += expected in ids[:1]
                    if expected in ids[:2]:
                        top_two_acceptable += 1
                        if len(hits) >= 2:
                            top_two_with_margin += 1
                            top_two_close += hits[0].score - hits[1].score < TOP_TWO_MARGIN
            for name, decision in decisions.items():
                if decision is None:
                    continue
                valid[name] += 1
                successes[name, 1] += decision == Decision("answer", (expected,))
                for intent_id in decision.intent_ids:
                    if intent_id != expected:
                        confusions[name][expected, intent_id] += 1
        for name in RANKERS:
            if name == "hybrid":
                recall = ", ".join(f"recall@{k} {_metric(successes[name, k], len(cases))}" for k in HYBRID_RECALL_CUTOFFS)
                print(f"dev hybrid {recall}")
            else:
                print(f"dev {name} top-1 {_metric(successes[name, 1], len(cases))}, "
                      f"top-3 {_metric(successes[name, 3], len(cases))}")
        print(f"dev hybrid top-2 policy acceptable {_metric(top_two_acceptable, len(cases))}")
        print(f"dev hybrid top-2 policy margin < {TOP_TWO_MARGIN:g} among acceptable pairs "
              f"{_metric(top_two_close, top_two_with_margin)}")
        for name in self.selectors:
            print(f"dev {name} final decision accuracy {_metric(successes[name, 1], valid[name])}")
        if "llm" in self.selectors:
            _print_llm_group("dev", valid["llm"], len(cases))
        for name, pairs in confusions.items():
            common = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:10]
            summary = ", ".join(f"{expected} -> {actual} ({count})" for (expected, actual), count in common)
            print(f"dev {name} confusions: {summary or 'none'}")
        examples = {intent.intent_id: len(intent.examples) for intent in self.index.intents}
        eligible = (intent_id for intent_id, count in dev_counts.items() if count >= 3)
        ordered = sorted(eligible, key=lambda intent_id: (hybrid_correct_by_intent[intent_id] / dev_counts[intent_id],
                                                         intent_id))
        print("dev hybrid per-intent top-1 accuracy (at least 3 dev questions)")
        for intent_id in ordered:
            accuracy = _metric(hybrid_correct_by_intent[intent_id], dev_counts[intent_id])
            print(f"  {intent_id} {accuracy}, training examples={examples[intent_id]}")

    def out_of_scope(self, cases: Sequence[dict[str, str]], *, limit: int | None = None) -> None:
        totals = Counter()
        valid = Counter()
        refusals = Counter()
        for row in cases:
            group = row["group"]
            if limit is not None and totals[group] >= limit:
                continue
            totals[group] += 1
            _, decisions = self.classify(row["question"])
            for name, decision in decisions.items():
                if decision is None:
                    continue
                valid[group, name] += 1
                refusals[group, name] += decision.kind == "none"
        for group in ("permesso", "off_topic"):
            for name in self.selectors:
                print(f"out-of-scope {group} {name} refusal rate {_metric(refusals[group, name], valid[group, name])}")
            if "llm" in self.selectors:
                _print_llm_group(f"out-of-scope {group}", valid[group, "llm"], totals[group])

    def heldout(self, source: Path, output: Path, *, limit: int | None = None) -> None:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"n", "question", "effective_label", "top_1_card_id"} <= set(reader.fieldnames or ()):
                raise ValueError("held-out CSV is missing required columns")
            rows = list(islice(reader, limit))
        intents = {intent.intent_id: intent for intent in self.index.intents}
        totals = Counter()
        valid = Counter()
        successes = Counter()
        output_rows = []
        for number, row in enumerate(rows, 2):
            question, row_id = row["question"] or "", row["n"] or ""
            if not question.strip() or not row_id.isascii() or not row_id.isdecimal():
                raise ValueError(f"held-out CSV row {number}: invalid question or row id")
            label = row["effective_label"]
            _, decisions = self.classify(question)
            output_row = [row_id]
            for name, decision in decisions.items():
                if decision is None:
                    output_row.extend(("error", ""))
                    continue
                valid[name] += 1
                totals[name, "correct"] += label == "correct"
                totals[name, "refusal"] += label in REFUSAL_LABELS
                output_row.extend((decision.kind, "|".join(decision.intent_ids)))
                if label == "correct" and decision.kind in {"answer", "multi"}:
                    successes[name, "correct"] += any(
                        intents[intent_id].answer is not None
                        and intents[intent_id].existing_card_id == row["top_1_card_id"]
                        for intent_id in decision.intent_ids
                    )
                elif label in REFUSAL_LABELS:
                    successes[name, "refusal"] += decision.kind == "none"
            output_rows.append(output_row)

        columns = ["n", *(column for name in self.selectors for column in (f"{name}_decision", f"{name}_intent_ids"))]
        _write_csv(output, columns, output_rows)
        for name in self.selectors:
            print(f"held-out {name} correct card retained {_metric(successes[name, 'correct'], totals[name, 'correct'])}")
            print(f"held-out {name} expected refusals {_metric(successes[name, 'refusal'], totals[name, 'refusal'])}")
        if "llm" in self.selectors:
            _print_llm_group("held-out", valid["llm"], len(rows))
        print(f"Held-out report: {output} ({len(rows)} rows)")

    def gold_heldout(self, source: Path, labels: Path, output: Path, *, limit: int | None = None) -> None:
        questions = {}
        for row in _load_csv(source, {"n", "question"}):
            row_id, question = (row["n"] or "").strip(), row["question"] or ""
            if not row_id.isascii() or not row_id.isdecimal() or row_id in questions or not question.strip():
                raise ValueError("held-out CSV has an invalid or duplicate row id or a missing question")
            questions[row_id] = question
        gold_rows = _load_csv(labels, {"n", "gold_intent", "alt_ok"})
        allowed = {intent.intent_id for intent in self.index.intents} | {"none", "clarify"}
        seen = set()
        labeled = []
        excluded = 0
        for row in gold_rows:
            row_id = (row["n"] or "").strip()
            gold, alternate = (row["gold_intent"] or "").strip(), (row["alt_ok"] or "").strip()
            if row_id in seen or row_id not in questions:
                raise ValueError("held-out gold CSV has a duplicate or unmatched row id")
            seen.add(row_id)
            if gold == "unsure":
                excluded += 1
                continue
            if gold not in allowed or (alternate and alternate not in allowed):
                raise ValueError("held-out gold CSV has an unknown gold or alternate intent")
            labeled.append((row_id, gold, alternate))

        counts = Counter()
        output_rows = []
        for row_id, gold, alternate in labeled[:limit]:
            _, decisions = self.classify(questions[row_id], cache_only=True)
            output_row = [row_id, gold, alternate]
            for name, decision in decisions.items():
                if decision is None:
                    outcome = "cache_miss"
                    output_row.extend(("", "", outcome))
                else:
                    outcome = _gold_outcome(decision, gold, alternate)
                    output_row.extend((decision.kind, "|".join(decision.intent_ids), outcome))
                counts[name, outcome] += 1
            output_rows.append(output_row)

        columns = ["n", "gold_intent", "alt_ok"]
        for name in self.selectors:
            columns.extend((f"{name}_decision", f"{name}_intent_ids", f"{name}_outcome"))
        _write_csv(output, columns, output_rows)
        print(f"Gold held-out rows={len(output_rows)} unsure_excluded={excluded}")
        for name in self.selectors:
            summary = " ".join(f"{outcome}={counts[name, outcome]}" for outcome in GOLD_OUTCOMES)
            print(f"gold held-out {name} {summary}")

    def print_latency(self) -> None:
        for stage, times in self.latencies.items():
            _print_percentiles(stage, times)
        if any(isinstance(selector, LLMSelector) for selector in self.selectors.values()):
            print(f"llm_rate_limit_wait total={sum(self.llm_waits) * 1000:.2f} ms n={len(self.llm_waits)} attempts")
            _print_percentiles("llm_provider_call", self.llm_calls)
            _print_percentiles("llm_end_to_end (hybrid retrieval + provider call)", self.llm_end_to_end)


def _print_percentiles(stage: str, times: Sequence[float]) -> None:
    if not times:
        print(f"{stage} latency median=n/a p95=n/a n=0")
        return
    median, p95 = np.percentile(np.array(times) * 1000, [50, 95])
    print(f"{stage} latency median={median:.2f} ms p95={p95:.2f} ms n={len(times)}")


def _write_csv(path: Path, columns: list[str], rows: list[list[str]]) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    load_local_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live-llm", action="store_true", help="allow Gemini requests on selection cache misses")
    mode.add_argument("--gold-only", action="store_true", help="run only the held-out gold evaluation from cache")
    parser.add_argument("--no-cache-read", action="store_true",
                        help="bypass cache reads for live LLM calls and continue writing successful responses")
    parser.add_argument("--model", help="embedding model override, or a Gemini model ID beginning with gemini-")
    parser.add_argument("--gemini-model", default=DEFAULT_INTENT_GEMINI_MODEL, help="Gemini model (default: %(default)s)")
    parser.add_argument("--candidates", type=int, default=DEFAULT_LLM_CANDIDATES, help="LLM candidates (default: %(default)s)")
    parser.add_argument("--max-rps", type=float, default=.2, help="maximum live requests per second (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="evaluate the first N questions in each group")
    parser.add_argument("--min-score", type=parse_threshold, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--min-margin", type=parse_threshold, default=DEFAULT_MIN_MARGIN)
    args = parser.parse_args()
    gold_path = DATA_DIR / "heldout_gold_intents.csv"
    has_gold = gold_path.is_file()
    if args.gold_only and not has_gold:
        parser.error("--gold-only requires data/heldout_gold_intents.csv")
    if args.no_cache_read and not args.live_llm:
        parser.error("--no-cache-read requires --live-llm")
    if args.candidates < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--candidates and --limit must be positive")
    if not math.isfinite(args.max_rps) or args.max_rps <= 0:
        parser.error("--max-rps must be positive and finite")
    embedding_model = os.getenv(EMBEDDING_MODEL_ENV) or DEFAULT_EMBEDDING_MODEL
    if args.model and args.model.removeprefix("models/").startswith("gemini-"):
        args.gemini_model = args.model
    elif args.model:
        embedding_model = args.model
    if not args.gold_only:
        print(f"TopOne fixed thresholds: min_score={args.min_score:g} min_margin={args.min_margin:g}. "
              "No threshold tuning performed by this run.", flush=True)

    selectors: dict[str, IntentSelector] = {"top1": TopOneSelector(args.min_score, args.min_margin)}
    llm = None
    start = perf_counter()
    try:
        if args.live_llm or has_gold:
            from messina_info.llm import GeminiProvider

            llm = LLMSelector(GeminiProvider(model=args.gemini_model, max_retries=0),
                              candidates=args.candidates, max_rps=args.max_rps, read_cache=not args.no_cache_read)
        if args.live_llm:
            selectors["llm"] = llm
            print(f"LLM candidates={args.candidates}, max_rps={args.max_rps:g}", flush=True)

        intents = load_intents(DEFAULT_INTENTS_PATH)
        index_start = perf_counter()
        index = IntentIndex(intents, SentenceTransformerEmbeddingProvider(embedding_model))
        if not args.gold_only:
            print(f"Index setup: {(perf_counter() - index_start) * 1000:.2f} ms", flush=True)
        heldout_path = DATA_DIR / "cards_heldout_labeled.csv"
        suffix = "_smoke" if args.limit is not None else ""
        if not args.gold_only:
            dev = _load_jsonl(DATA_DIR / "intents_dev_test.jsonl", "intent_id", "question", "qid")
            examples = {normalize_question(example) for intent in intents for example in intent.examples}
            intent_ids = {intent.intent_id for intent in intents}
            if len({case["qid"] for case in dev}) != len(dev):
                raise ValueError("dev set has duplicate qids")
            if any(case["intent_id"] not in intent_ids or normalize_question(case["question"]) in examples for case in dev):
                raise ValueError("dev set has an unknown intent id or overlaps with indexed examples")
            out_of_scope = _load_jsonl(OUT_OF_SCOPE, "group", "question")
            if Counter(row["group"] for row in out_of_scope) != {"permesso": 30, "off_topic": 15}:
                raise ValueError("out-of-scope data must contain 30 permesso and 15 off-topic questions")
            evaluation = IntentEvaluation(index, selectors)
            evaluation.dev(dev[:args.limit])
            evaluation.out_of_scope(out_of_scope, limit=args.limit)
            evaluation.heldout(heldout_path, DATA_DIR / f"intents_heldout_predictions{suffix}.csv", limit=args.limit)
            evaluation.print_latency()
        if has_gold and llm is not None:
            gold_evaluation = IntentEvaluation(index, {"top1": selectors["top1"], "llm": llm})
            gold_evaluation.gold_heldout(heldout_path, gold_path, DATA_DIR / f"heldout_gold_predictions{suffix}.csv",
                                         limit=args.limit)
    except Exception as exc:
        print(f"Evaluation failed ({type(exc).__name__}).")
        return 1
    finally:
        elapsed = "" if args.gold_only else f"Elapsed={(perf_counter() - start) * 1000:.0f} ms. "
        print(f"{elapsed}LLM provider attempts={llm.provider_calls if llm else 0}, "
              f"failed selections={llm.provider_errors if llm else 0}, "
              f"cache hits={llm.cache_hits if llm else 0}, cache errors={llm.cache_errors if llm else 0}.")
        if llm is not None and not args.gold_only:
            from messina_info.llm import SELECTION_ERROR_CLASSES

            counts = ", ".join(f"{kind}={llm.error_counts[kind]}" for kind in SELECTION_ERROR_CLASSES)
            print(f"LLM failed attempts by class (including retries): {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
