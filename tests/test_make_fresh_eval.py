import csv
import json
import math

import numpy as np
import pytest

from messina_info.intent_demo import LLMSelector
from messina_info.intent_retrieval import IntentIndex
from messina_info.intents import load_intents
from scripts import make_fresh_eval as fresh
from tests.test_intents import intent_data, write_intents


class FakeEmbedder:
    model_name = "fake-fresh-eval"
    dimension = 2

    def __init__(self, similarities):
        self.similarities = similarities

    def encode(self, texts):
        assert all(text.startswith("query: ") for text in texts)
        scores = [self.similarities.get(text.removeprefix("query: "), 0) for text in texts]
        return np.array([[2 * score, 2 * math.sqrt(1 - score**2)] for score in scores])


def message(text, date="2026-01-01", **fields):
    return {"type": "message", "date": date, "text": text, **fields}


def test_sample_balances_groups_and_excludes_known_questions(tmp_path):
    example = "Where is the train station?"
    dev = "When does registration start?"
    heldout = "How do I renew the library card?"
    thread = "Where do I submit the permesso forms?"
    near = "Which office takes the permesso forms?"
    boundary = "Where can I find the permesso form instructions?"
    intents = load_intents(write_intents(tmp_path / "intents.jsonl", intent_data(examples=[example])))
    (tmp_path / "intents_dev_test.jsonl").write_text(json.dumps({"question": dev}), encoding="utf-8")
    (tmp_path / "threads_permesso.jsonl").write_text(json.dumps({"question": thread}), encoding="utf-8")
    (tmp_path / "cards_heldout_labeled.csv").write_text(f"n,question\n1,{heldout}\n", encoding="utf-8")

    permit = [f"Как заполнить ричевуту для заявления номер {i}?" for i in range(39)] + [boundary]
    other = [f"Where do I find syllabus number {i} for this course?" for i in range(40)]
    messages = [message(question) for question in permit + other]
    messages.extend([
        *(message("   ".join(question.upper().split())) for question in (example, dev, heldout, thread)),
        message(near),
        message("When does the campus cafeteria open?", date="2025-12-31"),
        message("Кто летит в Милан из Мессины на этой неделе?"),
        message("Где сегодня можно поужинать рядом с университетом?"),
        message("Dove è la fermata?"),
        message(f"Where is the {'long' * 80} document?"),
        message(other[0].upper()),
    ])
    export = tmp_path / "group_result.json"
    export.write_text(json.dumps({"messages": messages}), encoding="utf-8-sig")
    exclusions = fresh.load_exclusions(tmp_path, intents)
    assert set(exclusions) == {example, dev, heldout, thread}
    reference_scores = dict.fromkeys((question.lower() for question in exclusions), 1)
    embedder = FakeEmbedder({**reference_scores, near.lower(): .96, boundary.lower(): .95})

    sample = fresh.sample_questions(export, exclusions, embedder)

    assert sample == fresh.sample_questions(export, exclusions, embedder)
    assert len(sample) == 80
    assert {q for group, q in sample if group == "permit"} == set(permit)
    assert {q for group, q in sample if group == "other"} == set(other)
    with pytest.raises(fresh.InsufficientQuestions, match="permit eligible=39 required=40"):
        fresh.sample_questions(export, exclusions, FakeEmbedder({**reference_scores, near.lower(): 1, boundary.lower(): 1}))


def test_cli_redacts_reports_decisions_and_reuses_rate_limited_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fresh, "PER_GROUP", 3)
    monkeypatch.setattr(fresh, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fresh, "load_local_dotenv", lambda: None)
    monkeypatch.setattr(fresh, "SentenceTransformerEmbeddingProvider", lambda: embedder)
    catalogue = write_intents(
        tmp_path / "intents.jsonl", intent_data(title="Documents"),
        intent_data(intent_id="fees", title="Fees", status="needs_answer", answer=None, examples=["Какая пошлина?"]),
    )
    monkeypatch.setattr(fresh, "DEFAULT_INTENTS_PATH", catalogue)
    monkeypatch.setattr(fresh, "IntentIndex", lambda intents, model: IntentIndex(intents, model, cache_dir=tmp_path))
    monkeypatch.setattr(fresh, "load_exclusions", lambda *_: [])
    embedder = FakeEmbedder({})
    sensitive = ["myname@www.example.com", "+39 333 123 4567", "@private", "RSSMRA85T10A562S",
                 "https://user@example.org/secret", "private.example.org"]
    questions = {
        "Where do I submit documents for permesso?": ("answer", ["docs"]),
        "How does permesso renewal work for visiting students?": ("multi", ["fees", "docs"]),
        "When should I send my permesso paperwork to the office?": ("clarify", ["fees"]),
        "Where can I find the required textbooks?": ("none", []),
        "When does the campus swimming pool open?": ("none", []),
        "How do I request a replacement bus pass?": ("error", []),
    }
    messages = [message(q) for q in questions]
    messages[0]["text"] = [messages[0]["text"] + " " + " ".join(sensitive[:-1]) + " ",
                            {"type": "link", "text": sensitive[-1]}]
    (tmp_path / "group_result.json").write_text(json.dumps({"messages": messages}), encoding="utf-8")
    now = 0.0
    calls = []

    def sleep(seconds):
        nonlocal now
        now += seconds

    class FakeLLM:
        model = "fake"

        def __init__(self, **kwargs):
            pass

        def generate_json(self, system, prompt, **kwargs):
            question = json.loads(prompt)["question"]
            assert all(value not in question for value in (*sensitive, "myname", "secret"))
            calls.append(now)
            sleep(.25)
            kind, ids = questions[question]
            return "invalid" if kind == "error" else json.dumps({"decision": kind, "intent_ids": ids})

    monkeypatch.setattr("messina_info.llm.GeminiProvider", FakeLLM)
    monkeypatch.setattr(fresh, "LLMSelector", lambda provider, **kwargs: LLMSelector(
        provider, cache_dir=tmp_path / "cache", clock=lambda: now, sleep=sleep, **kwargs,
    ))

    assert fresh.main(["--live-llm", "--max-rps", "0.5"]) == 1
    output = capsys.readouterr()
    assert output.out.splitlines() == ["permit answered=1 refused=0 clarify=1 multi=1",
                                       "other answered=0 refused=2 clarify=0 multi=0"]
    assert "provider_calls=6 failed_selections=1 cache_hits=0" in output.err
    assert "provider_latency_ms=1500" in output.err
    assert "invalid_json=1" in output.err
    assert calls == [0, 2, 4, 6, 8, 10]

    with (tmp_path / "fresh_eval.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == fresh.COLUMNS
        rows = list(reader)
    assert [row["n"] for row in rows] == list(map(str, range(1, 7)))
    assert {row["question"] for row in rows} == questions.keys()
    by_decision = {row["decision"]: row for row in rows}
    assert by_decision["multi"]["intent_ids"] == "fees|docs"
    assert by_decision["multi"]["intent_title"] == "Fees|Documents"
    assert by_decision["multi"]["answer_status"] == "needs_answer|official"
    assert by_decision["clarify"]["answer_status"] == "needs_answer"
    assert by_decision["none"]["intent_ids"] == by_decision["error"]["answer_status"] == ""

    assert fresh.main(["--live-llm", "--max-rps", "0.5"]) == 1
    assert len(calls) == 7
    assert "provider_calls=1 failed_selections=1 cache_hits=5" in capsys.readouterr().err
