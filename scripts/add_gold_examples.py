"""Add labelled group questions as extra examples of their gold card in the local catalogues.

Only questions with exactly one gold card are added (a question labelled with two cards
would blur both). Duplicates of existing examples are skipped. Each changed catalogue is
backed up next to itself as <name>.bak-<date> first. Nothing is printed except counts.

By default only the "tune" split of scripts/eval_card_retrieval.py is used, so "check"
stays a fair measurement. Use --splits tune check only once a fresh test set exists.

Usage (CMD, .venv active):
    python scripts\\add_gold_examples.py --dry-run
    python scripts\\add_gold_examples.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import eval_card_retrieval as ecr  # noqa: E402


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


def plan_additions(cases, splits) -> dict[str, list[str]]:
    additions: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        if case.split in splits and case.answerable and len(case.gold) == 1 and case.question.strip():
            additions[case.gold[0]].append(case.question.strip())
    return additions


def apply_additions(path: Path, additions: dict[str, list[str]], *, dry_run: bool) -> Counter:
    counts: Counter = Counter()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    for row in rows:
        seen = {_key(example) for example in row["examples"]}
        for question in additions.get(row["intent_id"], ()):
            if _key(question) in seen:
                counts["duplicate"] += 1
                continue
            row["examples"].append(question)
            seen.add(_key(question))
            counts["added"] += 1
    if counts["added"] and not dry_run:
        backup = path.with_name(f"{path.name}.bak-{date.today():%Y%m%d}")
        if not backup.exists():
            shutil.copy2(path, backup)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalogues", type=Path, nargs="+", default=list(ecr.DEFAULT_CATALOGUES))
    parser.add_argument("--splits", nargs="+", default=["tune"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    additions = plan_additions(ecr.load_cases(), set(args.splits))
    known = set()
    for path in args.catalogues:
        known |= {json.loads(line)["intent_id"] for line in path.read_text(encoding="utf-8-sig").splitlines()
                  if line.strip()}
        counts = apply_additions(path, additions, dry_run=args.dry_run)
        print(f"{path.name}: added {counts['added']}, duplicates skipped {counts['duplicate']}")
    missing = sorted(set(additions) - known)
    if missing:
        print(f"gold cards not found in the catalogues: {len(missing)}")
    if args.dry_run:
        print("dry run: nothing written")


if __name__ == "__main__":
    main()
