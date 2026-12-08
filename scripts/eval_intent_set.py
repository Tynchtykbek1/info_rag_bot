"""Measure the LLM intent selector on a labelled question set.

Live only: every uncached question costs one billed Gemini selection (plus up to
two retries on transient errors). Requests are spaced by --max-rps (default .2,
so 150 questions take at least ~12.5 minutes). Question text is never printed.

    python -X utf8 scripts/eval_intent_set.py --live-llm --cases CASES.jsonl \
        [--gold GOLD.txt] [--intents A.jsonl --intents B.jsonl] [--no-cache-read]

CASES is JSONL with a "question" field. GOLD has one line per case:
"<row> <intent_id> [<alt_id> ...]" or "<row> none". Without --gold every case is
expected to be refused (for example eval/intent_context_less.jsonl).

To stay inside a free daily quota, run --offset/--limit batches: successful
selections are cached, the run stops at the first quota_exhausted error, and a
final run over all cases then reports full metrics from the cache.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from messina_info.intents import DATA_DIR, DEFAULT_INTENTS_PATH, load_intents

ANSWERED = ("answer", "multi")


def load_gold(path: Path | None, count: int) -> dict[int, list[str]]:
    if path is None:
        return {row: ["none"] for row in range(count)}
    gold = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row, *ids = line.split()
            gold[int(row)] = ids
    if sorted(gold) != list(range(count)) or any(not ids for ids in gold.values()):
        raise ValueError("gold must label every case exactly once")
    return gold


def outcome(kind: str, picked: Sequence[str], gold: Sequence[str], statuses: dict[str, str]) -> str:
    if list(gold) == ["none"]:
        return "none_refused" if kind == "none" else "none_clarify" if kind == "clarify" else "none_wrongly_answered"
    if kind == "none":
        return "answerable_refused"
    if kind == "clarify":
        return "clarify"
    if picked[0] not in gold:
        return "wrong_intent"
    return "correct_needs_answer" if statuses[picked[0]] == "needs_answer" else "correct"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live-llm", action="store_true", help="required: allow billed Gemini requests")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--intents", type=Path, action="append")
    parser.add_argument("--max-rps", type=float, default=.2)
    parser.add_argument("--no-cache-read", action="store_true")
    parser.add_argument("--offset", type=int, default=0, help="first case to evaluate")
    parser.add_argument("--limit", type=int, help="number of cases to evaluate from --offset")
    parser.add_argument("--cache-dir", type=Path, help="directory for embedding and selection caches (default: data/)")
    parser.add_argument("--rows-out", type=Path, help="optional JSON file for per-row decisions (no question text)")
    args = parser.parse_args(argv)
    if not args.live_llm:
        parser.error("this evaluation calls Gemini; pass --live-llm to confirm")

    from messina_info.config import load_local_dotenv
    from messina_info.embeddings import SentenceTransformerEmbeddingProvider
    from messina_info.intent_demo import DEFAULT_INTENT_GEMINI_MODEL, IntentSelectionError, LLMSelector
    from messina_info.intent_retrieval import IntentIndex
    from messina_info.llm import GeminiProvider

    load_local_dotenv()
    questions = [json.loads(line)["question"] for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = load_gold(args.gold, len(questions))
    catalogue = tuple(intent for path in (args.intents or [DEFAULT_INTENTS_PATH]) for intent in load_intents(path))
    statuses = {intent.intent_id: intent.status for intent in catalogue}
    cache_root = args.cache_dir or DATA_DIR
    index = IntentIndex(catalogue, SentenceTransformerEmbeddingProvider(), cache_dir=cache_root / "intent_embeddings")
    selector = LLMSelector(GeminiProvider(model=DEFAULT_INTENT_GEMINI_MODEL, max_retries=0), candidates=8,
                           cache_dir=cache_root / "intent_selections", max_rps=args.max_rps,
                           read_cache=not args.no_cache_read)
    stop = len(questions) if args.limit is None else min(len(questions), args.offset + args.limit)
    latencies: list[float] = []
    counts: Counter[str] = Counter()
    rows = []
    quota_stop = False
    for row in range(args.offset, stop):
        question = questions[row]
        hits = index.rank(question, include_baselines=False, k=8).rankings["hybrid"]
        if gold[row] != ["none"]:
            counts["gold_in_top8"] += any(hit.intent.intent_id in gold[row] for hit in hits)
        try:
            decision = selector.select_strict(question, hits, on_attempt=lambda t: latencies.append(t.call_seconds))
        except IntentSelectionError as exc:
            if exc.error_class == "quota_exhausted":
                quota_stop = True
                print(f"stopped at case {row}: quota exhausted; rerun later from --offset {row}")
                break
            counts["failed_call"] += 1
            rows.append([row, "error", []])
            continue
        rows.append([row, decision.kind, list(decision.intent_ids)])
        counts[outcome(decision.kind, decision.intent_ids, gold[row], statuses)] += 1
    if args.rows_out:
        args.rows_out.write_text(json.dumps(rows), encoding="utf-8")
    wrong = counts["wrong_intent"] + counts["none_wrongly_answered"]
    evaluated = sum(1 for _ in rows)
    answerable = sum(gold[row] != ["none"] for row, *_ in rows)
    print(f"model={DEFAULT_INTENT_GEMINI_MODEL} intents={len(catalogue)} cases={len(questions)} "
          f"evaluated={evaluated} answerable={answerable} complete={evaluated == len(questions) and not quota_stop}")
    print(f"provider_calls={selector.provider_calls} provider_errors={selector.provider_errors} "
          f"retried={dict(selector.error_counts)} cache_hits={selector.cache_hits}")
    if latencies:
        p95 = sorted(latencies)[max(0, int(.95 * len(latencies)) - 1)]
        print(f"provider latency median={statistics.median(latencies):.2f}s p95={p95:.2f}s")
    print(" ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    print(f"wrong answers={wrong}/{evaluated} ({wrong / max(1, evaluated):.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
