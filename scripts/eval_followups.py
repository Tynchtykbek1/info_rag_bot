"""Follow-up questions in the cards bot: does remembering the previous question help, and does it hurt?

Data: data/sch_work/followup_test.json is a list of [first_question, follow_up]; followup_test_gold.txt
holds "index card_id..." lines, labelled before the dialog code existed. "standalone" pairs every
answerable question of the card-retrieval check split with an unrelated previous question.
Offline by default; --live also asks Gemini (counts and errors are reported).
"""

from __future__ import annotations

import argparse
import json
import random
import time

from messina_info.config import load_local_dotenv
from messina_info.embeddings import SentenceTransformerEmbeddingProvider
from messina_info.intent_demo import IntentDemo, LLMSelector, build_intent_demo
from messina_info.intents import DATA_DIR
from scripts import eval_card_retrieval as retrieval

WORK = DATA_DIR / "sch_work"


def followup_cases(name: str = "followup_test") -> list[tuple[str, str, set[str]]]:
    """A line with a number and no card ids means no card answers it: refusing is the right reply."""
    pairs = json.loads((WORK / f"{name}.json").read_text(encoding="utf-8"))
    cases = []
    for line in (WORK / f"{name}_gold.txt").read_text(encoding="utf-8").splitlines():
        number, *labels = line.split()
        previous, current = pairs[int(number)]
        cases.append((previous, current, set(labels)))
    return cases


def standalone_cases() -> list[tuple[str, str, set[str]]]:
    rows = [case for case in retrieval.load_cases() if case.split == "check" and case.answerable]
    shuffled = rows[:]
    random.Random(20261216).shuffle(shuffled)
    return [(other.question, case.question, set(case.gold)) for case, other in zip(rows, shuffled)
            if other.question != case.question]


def offline(demo: IntentDemo, name: str, cases: list) -> None:
    for memory in (False, True):
        first = top5 = in8 = 0
        for previous, current, gold in cases:
            previous = previous if memory else None
            order = demo._search(current, previous, 8)[0]  # buttons and top1 use this order
            ids = [hit.intent.intent_id for hit in order]
            first += bool(ids) and ids[0] in gold
            top5 += bool(gold & set(ids[:5]))
            selector, demo.selector = demo.selector, LLMSelector(None)  # type: ignore[arg-type]
            in8 += bool(gold & {hit.intent.intent_id for hit in demo._search(current, previous, 8)[0]})
            demo.selector = selector
        n = len(cases)
        print(f"{name:10} memory={memory!s:5} n={n} R@1={first / n:.1%} R@5={top5 / n:.1%} "
              f"in Gemini's 8={in8 / n:.1%}")


def live(demo: IntentDemo, cases: list, delay: float, memories: tuple[bool, ...], label: str) -> None:
    for memory in memories:
        right = wrong = refused = refused_rightly = errors = 0
        for previous, current, gold in cases:
            hits, asked, _ = demo._search(current, previous if memory else None, 8)
            time.sleep(delay)
            try:
                decision = demo.selector.select_strict(asked, hits)
            except Exception:
                errors += 1
                continue
            if not decision.intent_ids:
                refused += 1
                refused_rightly += not gold
            elif gold & set(decision.intent_ids):
                right += 1
            else:
                wrong += 1
        print(f"live {label} memory={memory!s:5} n={len(cases)} right={right} wrong={wrong} "
              f"refused={refused} (no card: {refused_rightly} of {sum(not gold for _, _, gold in cases)}) "
              f"errors={errors}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="also ask Gemini for the follow-up set")
    parser.add_argument("--delay-seconds", type=float, default=4.5)
    parser.add_argument("--set", default="followup_test", help="name of the pair file in data/sch_work")
    parser.add_argument("--memory-only", action="store_true", help="live: skip the run without memory")
    parser.add_argument("--label", default="", help="live: a tag printed with the counts")
    args = parser.parse_args()
    load_local_dotenv()
    paths = [DATA_DIR / f"intents_{name}_v1.jsonl" for name in ("permesso", "scholarship", "contacts", "gaps")]
    demo = build_intent_demo(paths, SentenceTransformerEmbeddingProvider("BAAI/bge-m3"),
                             "llm" if args.live else "top1", .8, .08, method="sum")
    followups = followup_cases(args.set)
    if args.live:
        live(demo, followups, args.delay_seconds, (True,) if args.memory_only else (False, True), args.label)
        return
    offline(demo, "follow-up", followups)
    offline(demo, "standalone", standalone_cases())


if __name__ == "__main__":
    main()
