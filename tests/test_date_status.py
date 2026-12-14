import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from messina_info.date_status import correct_date_status
from messina_info.llm import StructuredResponse
from messina_info.rag import RAGService
from messina_info.retrieval import IndexManifest, RetrievalDocument, RetrievalIndex

TODAY = date(2026, 12, 14)
CASES = Path(__file__).resolve().parents[1] / "eval" / "date_status_cases.jsonl"


def _cases():
    return [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("case", _cases(), ids=lambda case: case["id"])
def test_offline_date_status_eval_cases(case) -> None:
    result = correct_date_status(case["answer"], date.fromisoformat(case["today"]), case["language"])
    assert result.text == case["expected"]


def test_future_deadline_called_passed_is_corrected() -> None:
    result = correct_date_status("Дедлайн 15 декабря 2026 года уже прошла.", TODAY, "ru")
    assert result.text == "Дедлайн 15 декабря 2026 года ещё не прошла."
    assert result.corrections == ("2026-12-15: not passed",)


def test_today_is_not_passed() -> None:
    text = "Срок до 14.12.2026 уже истек."
    assert correct_date_status(text, TODAY, "ru").text == "Срок до 14.12.2026 ещё не истек."


def test_correct_past_status_is_kept() -> None:
    text = "Дедлайн был 30 сентября 2026 года и уже прошел."
    result = correct_date_status(text, TODAY, "ru")
    assert result.text == text and result.corrections == ()


def test_marker_goes_to_its_nearest_date_only() -> None:
    text = "Первый срок 30 сентября 2026 года уже прошёл, второй — 31 марта 2027 года."
    assert correct_date_status(text, TODAY, "ru").text == text


def test_past_note_only_in_deadline_sentences() -> None:
    assert correct_date_status("Деньги пришли 10 ноября 2026 года.", TODAY, "ru").corrections == ()
    fixed = correct_date_status("Оплатить нужно до 10 ноября 2026 года.", TODAY, "ru").text
    assert fixed == "Оплатить нужно до 10 ноября 2026 года (уже прошло)."


def test_start_date_gets_no_note() -> None:
    text = "Приём заявок идёт с 16 ноября 2026 года до 31 января 2027 года."
    assert correct_date_status(text, TODAY, "ru").text == text


def test_dates_are_never_changed() -> None:
    text = "Срок 15 декабря 2026 года уже прошел, и 01.12.2026 тоже."
    result = correct_date_status(text, TODAY, "ru").text
    assert "15 декабря 2026 года" in result and "01.12.2026" in result


def test_text_without_dates_is_untouched() -> None:
    text = "Справку о составе семьи можно использовать прошлогоднюю, срок уже прошел."
    assert correct_date_status(text, TODAY, "ru").text == text


class _Embeddings:
    model_name = "fake"
    dimension = 2

    def encode(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class _LLM:
    def __init__(self, answer):
        self.answer = answer

    def generate(self, system_instruction, user_prompt):
        return StructuredResponse(answerable=True, answer=self.answer, cited_source_ids=["tg-100-7"], reason="ok")


def test_rag_answer_gets_deterministic_date_status() -> None:
    text = "Льготный проезд действует до 15 декабря 2026 года."
    document = RetrievalDocument(
        "a", 100, 7, None, "ru", 0, "https://trusted.test/7", text, hashlib.sha256(b"a").hexdigest()
    )
    manifest = IndexManifest(1, "fake", 2, 1, "x", "2025-01-01T00:00:00Z")
    index = RetrievalIndex(np.asarray([[1.0, 0.0]], dtype=np.float32), [document], manifest, _Embeddings())
    llm = _LLM("Льготный проезд действует до 15 декабря 2026 года (дедлайн уже прошел).")
    result = RAGService(index, llm, today=lambda: TODAY).answer("проезд", "ru")
    assert result.status == "answered"
    assert result.answer == "Льготный проезд действует до 15 декабря 2026 года (дедлайн ещё не прошел)."
