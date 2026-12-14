"""Offline eval for deterministic deadline status corrections (no LLM calls).

Usage:
    python scripts/eval_date_status.py            # current corrector
    python scripts/eval_date_status.py --baseline # no correction
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(cases: list[dict], correct) -> dict:
    failures = []
    for case in cases:
        output = correct(case["answer"], date.fromisoformat(case["today"]), case["language"])
        if output != case["expected"]:
            failures.append({"id": case["id"], "got": output, "expected": case["expected"]})
    return {"cases": len(cases), "passed": len(cases) - len(failures), "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ROOT / "eval" / "date_status_cases.jsonl")
    parser.add_argument("--baseline", action="store_true", help="score the unchanged answers")
    args = parser.parse_args()
    if args.baseline:
        correct = lambda answer, today, language: answer  # noqa: E731
    else:
        from messina_info.date_status import correct_date_status

        correct = lambda answer, today, language: correct_date_status(answer, today, language).text  # noqa: E731
    report = run(load_cases(args.cases), correct)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
