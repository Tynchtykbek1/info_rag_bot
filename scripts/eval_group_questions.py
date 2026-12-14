"""Live end-to-end evaluation of the channel bot on real student-group questions.

Runs each case in eval/group_questions_v1.jsonl through the same ChatService that
BOT_MODE=channel builds (local routing, Gemini interpretation, contextual
retrieval with the ONNX reranker, grounded Gemini answer, citation and factual
validation). Each case gets its own fresh conversation in a temporary SQLite file,
so the real messina.db is never touched.

This makes billed Gemini calls. Run it only by explicit command:

    python scripts/eval_group_questions.py --run-id baseline-f248307 --delay-seconds 4

A case usually costs one answer call, plus one interpretation call when the local
router is unsure, plus one call per history turn. Every Gemini request (including
retries) is counted, timed and its token usage recorded. Records are appended to
--records, and cases already present there are skipped unless a provider request
failed, so an interrupted or quota-limited run can be resumed with the same command. --report-only rebuilds the report from records
without any network access.

Scoring (no LLM judge):
- action: the observed action must match expected_action. For SEARCH cases the
  observed action is ANSWERED or FALLBACK; when the case has a gold
  "answerable" flag, ANSWERED is only correct if answerable is true and FALLBACK
  only if it is false.
- language: a non-empty reply must be written in the case language (Cyrillic for
  ru, Latin for en/it).
- must_mention: optional lower-case substrings that a correct answer contains.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "eval" / "group_questions_v1.jsonl"
DEFAULT_RECORDS = ROOT / ".eval-results" / "group-questions-records.jsonl"
DEFAULT_REPORT = ROOT / ".eval-results" / "group-questions-report.json"

ACTIONS = {"SEARCH", "CLARIFY", "OUT_OF_SCOPE", "SMALL_TALK"}
ROUTE_TO_ACTION = {"SMALL_TALK": "SMALL_TALK", "OUT_OF_DOMAIN": "OUT_OF_SCOPE", "UNCLEAR": "CLARIFY"}
_CYRILLIC = re.compile(r"[а-яё]", re.I)
_LATIN = re.compile(r"[a-z]", re.I)


# ----------------------------------------------------------------- dataset ---

def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        for key in ("id", "language", "category", "message", "expected_action"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f"line {number}: missing {key}")
        if case["id"] in seen:
            raise ValueError(f"line {number}: duplicate id {case['id']}")
        if case["language"] not in {"ru", "en", "it"}:
            raise ValueError(f"line {number}: bad language")
        if case["expected_action"] not in ACTIONS:
            raise ValueError(f"line {number}: bad expected_action")
        if case.get("answerable") not in (None, True, False):
            raise ValueError(f"line {number}: answerable must be true, false or absent")
        seen.add(case["id"])
        case.setdefault("history", [])
        case.setdefault("tags", [])
        case.setdefault("must_mention", [])
        cases.append(case)
    return cases


# ----------------------------------------------------------------- scoring ---

def observed_action(route: str, status: str) -> str:
    if route in ROUTE_TO_ACTION:
        return ROUTE_TO_ACTION[route]
    return "ANSWERED" if status == "answered" else "FALLBACK"


def language_ok(text: str, language: str) -> bool:
    if not text.strip():
        return True
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return True
    cyrillic = sum(1 for char in letters if _CYRILLIC.match(char))
    share = cyrillic / len(letters)
    return share >= 0.25 if language == "ru" else share < 0.2


def score(case: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    action = observed_action(record["route"], record["status"])
    expected = case["expected_action"]
    if expected == "SEARCH":
        answerable = case.get("answerable")
        if answerable is None:
            action_ok = action in {"ANSWERED", "FALLBACK"}
        else:
            action_ok = action == ("ANSWERED" if answerable else "FALLBACK")
    else:
        action_ok = action == expected
    if record.get("technical_reason") == "provider_error" or record.get("error"):
        action_ok = False
    answer = record.get("answer", "")
    mention = [m for m in case.get("must_mention", []) if m.lower() not in answer.lower()]
    mention_ok = not mention if action == "ANSWERED" and case.get("must_mention") else None
    return {
        "observed_action": action,
        "action_ok": action_ok,
        "language_ok": language_ok(answer, case["language"]),
        "must_mention_missing": mention,
        "must_mention_ok": mention_ok,
        "error": record.get("error"),
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def build_report(
    cases: Iterable[dict[str, Any]],
    records: dict[str, dict[str, Any]],
    *,
    price_in_per_m: float | None = None,
    price_out_per_m: float | None = None,
) -> dict[str, Any]:
    rows = []
    for case in cases:
        record = records.get(case["id"])
        if record is not None:
            rows.append((case, record, score(case, record)))
    by_category: dict[str, Counter] = defaultdict(Counter)
    failures = []
    for case, record, result in rows:
        bucket = by_category[case["category"]]
        bucket["cases"] += 1
        bucket["action_ok"] += result["action_ok"]
        bucket["language_ok"] += result["language_ok"]
        bucket[result["observed_action"]] += 1
        if record.get("error"):
            bucket["errors"] += 1
        if not (result["action_ok"] and result["language_ok"]) or result["must_mention_ok"] is False:
            failures.append({
                "id": case["id"], "expected": case["expected_action"],
                "answerable": case.get("answerable"), **result,
                "reason": record.get("technical_reason"),
            })
    latencies = [record["latency_ms"] for _, record, _ in rows]
    calls = sum(record["llm_calls"] for _, record, _ in rows)
    tokens_in = sum(record["tokens_in"] for _, record, _ in rows)
    tokens_out = sum(record["tokens_out"] for _, record, _ in rows)
    cost = None
    if price_in_per_m is not None and price_out_per_m is not None:
        cost = round(tokens_in / 1e6 * price_in_per_m + tokens_out / 1e6 * price_out_per_m, 4)
    total = len(rows)
    return {
        "cases": total,
        "action_accuracy": round(sum(r["action_ok"] for _, _, r in rows) / total, 3) if total else None,
        "language_accuracy": round(sum(r["language_ok"] for _, _, r in rows) / total, 3) if total else None,
        "observed_actions": dict(Counter(r["observed_action"] for _, _, r in rows)),
        "fallback_reasons": dict(Counter(
            record.get("technical_reason") for _, record, r in rows if r["observed_action"] == "FALLBACK")),
        "errors": sum(1 for _, record, _ in rows if record.get("error")),
        "provider": {
            "llm_calls": calls,
            "llm_calls_per_case": round(calls / total, 2) if total else None,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "estimated_cost_usd": cost,
            "latency_ms_p50": _percentile(latencies, 50),
            "latency_ms_p95": _percentile(latencies, 95),
            "latency_ms_mean": round(statistics.mean(latencies)) if latencies else None,
        },
        "by_category": {key: dict(value) for key, value in sorted(by_category.items())},
        "failures": failures,
    }


# ------------------------------------------------------------- live runner ---

@dataclass
class CallMeter:
    calls: int = 0
    errors: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    provider_ms: float = 0.0
    error_kinds: list[str] = field(default_factory=list)

    def snapshot(self) -> tuple[int, int, int, int, float]:
        return self.calls, self.errors, self.tokens_in, self.tokens_out, self.provider_ms


def instrument(client: Any, meter: CallMeter) -> None:
    """Count, time and read token usage of every generate_content request."""

    models = client.models
    original = models.generate_content

    def counted(*args: Any, **kwargs: Any) -> Any:
        meter.calls += 1
        start = time.perf_counter()
        try:
            response = original(*args, **kwargs)
        except Exception as exc:
            meter.errors += 1
            meter.error_kinds.append(f"{type(exc).__name__}:{getattr(exc, 'code', '')}")
            raise
        finally:
            meter.provider_ms += (time.perf_counter() - start) * 1000
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            meter.tokens_in += getattr(usage, "prompt_token_count", 0) or 0
            meter.tokens_out += (getattr(usage, "candidates_token_count", 0) or 0) + (
                getattr(usage, "thoughts_token_count", 0) or 0)
        return response

    models.generate_content = counted


def _load_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records[record["id"]] = record
    return records


def _finished(record: dict[str, Any] | None) -> bool:
    """Provider failures (quota, 429, timeouts) are retried on the next run."""
    return record is not None and not record.get("llm_errors") and not record.get("error") \
        and record.get("technical_reason") != "provider_error"


def run_live(args: argparse.Namespace, cases: list[dict[str, Any]], records_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from messina_info.bot_settings import BotSettings, create_chat_service, load_bot_settings
    from messina_info.config import load_local_dotenv

    load_local_dotenv()
    environ = dict(os.environ)
    environ.setdefault("TELEGRAM_BOT_TOKEN", "unused-by-evaluation")
    environ["BOT_MODE"] = "channel"
    settings = load_bot_settings(environ)
    if not isinstance(settings, BotSettings):
        raise SystemExit("channel settings expected")
    with tempfile.TemporaryDirectory() as tmp:
        settings = dataclasses.replace(settings, database_path=Path(tmp) / "eval.db")
        service = create_chat_service(settings)
        llm = service.rag_service.llm
        meter = CallMeter()
        instrument(llm._load_client(), meter)
        done = _load_records(records_path)
        records_path.parent.mkdir(parents=True, exist_ok=True)
        todo = [case for case in cases if not _finished(done.get(case["id"]))]
        print(f"model={llm.model} cases={len(todo)} skipped={len(cases) - len(todo)}", file=sys.stderr)
        for number, case in enumerate(todo, 1):
            chat_id = f"{args.run_id}:{case['id']}"
            before = meter.snapshot()
            start = time.perf_counter()
            error = None
            result = None
            try:
                for turn in case["history"]:
                    service.reply(platform="eval", external_chat_id=chat_id, external_user_id=None,
                                  query=turn, language=case["language"])
                result = service.reply(platform="eval", external_chat_id=chat_id, external_user_id=None,
                                       query=case["message"], language=case["language"])
            except Exception as exc:  # the bot answers with a temporary error here
                error = type(exc).__name__
            latency = (time.perf_counter() - start) * 1000
            after = meter.snapshot()
            answer = result.rag_answer if result else None
            record = {
                "id": case["id"],
                "run_id": args.run_id,
                "model": llm.model,
                "route": result.route.value if result else "ERROR",
                "status": answer.status if answer else "error",
                "technical_reason": answer.technical_reason if answer else error,
                "answer": answer.answer if answer else "",
                "message_ids": list(answer.message_ids) if answer else [],
                "retrieval_query": result.contextual_query.retrieval_query if result else "",
                "latency_ms": round(latency),
                "llm_calls": after[0] - before[0],
                "llm_errors": after[1] - before[1],
                "tokens_in": after[2] - before[2],
                "tokens_out": after[3] - before[3],
                "provider_ms": round(after[4] - before[4]),
                "error": error,
            }
            with records_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            verdict = score(case, record)
            print(f"[{number}/{len(todo)}] {case['id']} {verdict['observed_action']} "
                  f"ok={verdict['action_ok']} calls={record['llm_calls']} {record['latency_ms']}ms",
                  file=sys.stderr)
            if number < len(todo):
                time.sleep(args.delay_seconds)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--run-id", default="local")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--category", action="append", help="only these categories (repeatable)")
    parser.add_argument("--delay-seconds", type=float, default=4.0)
    parser.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    parser.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    parser.add_argument("--report-only", action="store_true", help="no network: rebuild the report")
    args = parser.parse_args(argv)

    cases = load_cases(args.dataset)
    if args.category:
        cases = [case for case in cases if case["category"] in set(args.category)]
    cases = cases[args.offset:]
    if args.limit is not None:
        cases = cases[:args.limit]
    if not args.report_only:
        run_live(args, cases, args.records)
    records = _load_records(args.records)
    report = build_report(cases, records, price_in_per_m=args.price_in, price_out_per_m=args.price_out)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {key: report[key] for key in ("cases", "action_accuracy", "language_accuracy",
                                            "observed_actions", "errors", "provider")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
