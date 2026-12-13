import json
from collections import Counter

from messina_info.config import PROJECT_ROOT


CASES = PROJECT_ROOT / "eval" / "intent_context_less.jsonl"


def test_context_less_cases_are_synthetic_unique_and_cover_each_failure_kind():
    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(set(row) == {"kind", "question"} and row["question"].strip() for row in rows)
    assert len({row["question"] for row in rows}) == len(rows)
    assert Counter(row["kind"] for row in rows) == {
        "fragment": 10, "detail_mismatch": 10, "request_to_people": 4, "statement": 2,
    }


def test_eval_intent_set_refuses_without_live_flag(capsys):
    import pytest
    from scripts.eval_intent_set import main

    with pytest.raises(SystemExit):
        main(["--cases", str(CASES)])
    assert "--live-llm" in capsys.readouterr().err


def test_eval_intent_set_outcomes():
    from scripts.eval_intent_set import outcome

    statuses = {"a": "official", "b": "needs_answer"}
    assert outcome("answer", ["a"], ["a"], statuses) == "correct"
    assert outcome("answer", ["b"], ["b"], statuses) == "correct_needs_answer"
    assert outcome("answer", ["a"], ["b"], statuses) == "wrong_intent"
    assert outcome("multi", ["a", "b"], ["none"], statuses) == "none_wrongly_answered"
    assert outcome("none", [], ["none"], statuses) == "none_refused"
    assert outcome("none", [], ["a"], statuses) == "answerable_refused"
