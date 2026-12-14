import json
from pathlib import Path

import pytest

from scripts import eval_group_questions as evalq

DATASET = Path(__file__).resolve().parents[1] / "eval" / "group_questions_v1.jsonl"


def _case(**overrides):
    case = {"id": "c1", "language": "ru", "category": "scholarship", "message": "q?",
            "expected_action": "SEARCH", "history": [], "tags": [], "must_mention": []}
    case.update(overrides)
    return case


def _record(**overrides):
    record = {"id": "c1", "route": "DOMAIN_QUERY", "status": "answered", "answer": "Ответ",
              "technical_reason": "supported", "latency_ms": 100, "llm_calls": 1,
              "tokens_in": 1000, "tokens_out": 100, "error": None}
    record.update(overrides)
    return record


def test_checked_in_dataset_is_valid_and_anonymous():
    cases = evalq.load_cases(DATASET)
    assert len(cases) >= 150
    assert {case["expected_action"] for case in cases} == evalq.ACTIONS
    assert {case["language"] for case in cases} == {"ru", "en", "it"}
    text = DATASET.read_text(encoding="utf-8")
    assert "@" not in text and "t.me/" not in text


def test_load_cases_rejects_duplicates_and_bad_labels(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(_case()) + "\n" + json.dumps(_case()) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        evalq.load_cases(path)
    path.write_text(json.dumps(_case(expected_action="ANSWER")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected_action"):
        evalq.load_cases(path)
    path.write_text(json.dumps(_case(answerable="yes")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="answerable"):
        evalq.load_cases(path)


@pytest.mark.parametrize(("route", "status", "action"), [
    ("SMALL_TALK", "answered", "SMALL_TALK"),
    ("OUT_OF_DOMAIN", "answered", "OUT_OF_SCOPE"),
    ("UNCLEAR", "answered", "CLARIFY"),
    ("DOMAIN_QUERY", "answered", "ANSWERED"),
    ("DOMAIN_QUERY", "fallback", "FALLBACK"),
])
def test_observed_action(route, status, action):
    assert evalq.observed_action(route, status) == action


def test_search_scoring_uses_gold_answerability():
    assert evalq.score(_case(), _record())["action_ok"]
    assert evalq.score(_case(), _record(status="fallback"))["action_ok"]
    assert not evalq.score(_case(answerable=False), _record())["action_ok"]
    assert not evalq.score(_case(answerable=True), _record(status="fallback"))["action_ok"]
    assert not evalq.score(_case(), _record(status="fallback", technical_reason="provider_error"))["action_ok"]
    assert not evalq.score(_case(expected_action="OUT_OF_SCOPE"), _record())["action_ok"]


def test_language_check():
    assert evalq.language_ok("Да, нужен ISEE и ricevuta.", "ru")
    assert not evalq.language_ok("You need the ISEE.", "ru")
    assert not evalq.language_ok("Нужен ISEE.", "en")
    assert evalq.language_ok("", "it")


def test_must_mention_only_checked_for_answers():
    case = _case(must_mention=["isee"])
    assert evalq.score(case, _record(answer="Нужен ISEE"))["must_mention_ok"] is True
    assert evalq.score(case, _record(answer="Нужен паспорт"))["must_mention_ok"] is False
    assert evalq.score(case, _record(status="fallback"))["must_mention_ok"] is None


def test_report_counts_calls_cost_and_failures():
    cases = [_case(id="a"), _case(id="b", expected_action="SMALL_TALK", category="small_talk")]
    records = {"a": _record(id="a"), "b": _record(id="b", llm_calls=0, tokens_in=0, tokens_out=0)}
    report = evalq.build_report(cases, records, price_in_per_m=0.1, price_out_per_m=0.4)
    assert report["cases"] == 2
    assert report["action_accuracy"] == 0.5
    assert report["provider"]["llm_calls"] == 1
    assert report["provider"]["estimated_cost_usd"] == pytest.approx(0.0001 + 0.00004, abs=1e-4)
    assert [failure["id"] for failure in report["failures"]] == ["b"]


class _Usage:
    prompt_token_count = 10
    candidates_token_count = 3
    thoughts_token_count = None


class _Models:
    def __init__(self):
        self.fail = False

    def generate_content(self, **kwargs):
        if self.fail:
            raise RuntimeError("boom")
        return type("Response", (), {"usage_metadata": _Usage()})()


def test_instrument_counts_requests_tokens_and_errors():
    client = type("Client", (), {})()
    client.models = _Models()
    meter = evalq.CallMeter()
    evalq.instrument(client, meter)
    client.models.generate_content(model="m")
    client.models.fail = True
    with pytest.raises(RuntimeError):
        client.models.generate_content(model="m")
    assert (meter.calls, meter.errors, meter.tokens_in, meter.tokens_out) == (2, 1, 10, 3)


def test_provider_failures_are_not_treated_as_finished():
    assert evalq._finished(_record())
    assert evalq._finished(_record(llm_errors=0))
    assert not evalq._finished(None)
    assert not evalq._finished(_record(llm_errors=2))  # e.g. interpreter quota error degraded to UNCLEAR
    assert not evalq._finished(_record(technical_reason="provider_error"))
    assert not evalq._finished(_record(error="RuntimeError"))
