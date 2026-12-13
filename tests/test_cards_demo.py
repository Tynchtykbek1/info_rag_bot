import json

import numpy as np
import pytest

from messina_info.cards_demo import DEMO_NOTICE, REFUSAL, CardIndex, CardsDemo, load_cards


def card_data(**overrides):
    return {
        "id": "permit",
        "topic": "permesso",
        "question": "Где взять бланк?",
        "answer": "Бланк можно получить на почте.",
        "status": "unverified",
        "source_urls": [],
        "confirmations": 1,
        "first_seen": "2026-09-01",
        "last_seen": "2026-09-10",
        "valid_for_academic_year": None,
        "language": "ru",
        "supporting_message_ids": ["synthetic-thread"],
        **overrides,
    }


def write_cards(path, *rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    return path


class FakeEmbedder:
    model_name = "fake-e5"
    dimension = 2

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.array([
            [0, 1] if text == "query: Когда обед?" else
            [1, 0.1] if text.startswith("passage: Когда подавать?") else
            [1, 0]
            for text in texts
        ])


def test_loads_jsonl_as_knowledge_cards(tmp_path):
    path = write_cards(tmp_path / "cards.jsonl", card_data())
    card, = load_cards(path)
    assert card.id == "permit"
    assert card.first_seen.isoformat() == "2026-09-01"
    assert card.supporting_message_ids == ("synthetic-thread",)


@pytest.mark.parametrize("overrides, error", [
    ({"status": "unknown"}, "Unknown knowledge card status"),
    ({"status": "official"}, "at least one source URL"),
    ({"source_urls": ["https://[private-value"]}, "absolute HTTP or HTTPS"),
    ({"source_urls": "https://example.org"}, "source_urls must be an array"),
    ({"first_seen": 20260901}, "first_seen must be a date"),
    ({"last_seen": "2026-08-10"}, "First seen must be"),
    ({"confirmations": True}, "non-negative integer"),
])
def test_invalid_card_reports_line_and_reason_without_text(tmp_path, overrides, error):
    path = write_cards(tmp_path / "cards.jsonl", card_data(), card_data(id="other", **overrides))
    with pytest.raises(ValueError, match=rf"cards\.jsonl:2: .*{error}") as exc:
        load_cards(path)
    assert "private-value" not in str(exc.value)


def test_duplicate_ids_and_missing_file_are_rejected(tmp_path):
    path = tmp_path / "cards.jsonl"
    with pytest.raises(ValueError, match="Cannot read cards JSONL"):
        load_cards(path)
    write_cards(path, card_data(), card_data())
    with pytest.raises(ValueError, match="cards.jsonl:2: duplicate card id"):
        load_cards(path)


def test_e5_prefixes_and_cache_reuse_and_invalidation(tmp_path):
    path = write_cards(tmp_path / "cards.jsonl", card_data())
    embedder = FakeEmbedder()
    cache_dir = tmp_path / "cache"
    index = CardIndex(load_cards(path), embedder, cache_dir=cache_dir)
    first, = index.search_many(["Где взять бланк?"], k=3)
    assert first[0].score == pytest.approx(1)
    assert embedder.calls == [["passage: Где взять бланк?\nБланк можно получить на почте."], ["query: Где взять бланк?"]]
    warm_embedder = FakeEmbedder()
    CardIndex(load_cards(path), warm_embedder, cache_dir=cache_dir)
    assert warm_embedder.calls == []
    write_cards(path, card_data(answer="Новый текст."))
    CardIndex(load_cards(path), warm_embedder, cache_dir=cache_dir)
    assert warm_embedder.calls == [["passage: Где взять бланк?\nНовый текст."]]


@pytest.mark.parametrize("status, label", [
    ("official", "Официальная информация"),
    ("student_experience", "По опыту студентов, не официально"),
    ("unverified", "Не проверено, уточните в Questura"),
])
def test_answer_format_and_labels(tmp_path, status, label):
    url = "https://example.org/permesso"
    path = write_cards(tmp_path / "cards.jsonl", card_data(status=status, source_urls=[url]))
    service = CardsDemo(CardIndex(load_cards(path), FakeEmbedder(), cache_dir=tmp_path))
    reply = service.reply("Где взять бланк?")
    assert not reply.refused
    assert reply.text == (
        f"{DEMO_NOTICE}\n\nБланк можно получить на почте.\n\n{label}\n"
        f"по сообщениям за 01.09.2026 — 10.09.2026\nИсточники\n{url}"
    )


def test_threshold_refuses_and_close_hits_show_both(tmp_path):
    path = write_cards(
        tmp_path / "cards.jsonl", card_data(),
        card_data(id="timing", question="Когда подавать?", answer="Проверьте дату подачи."),
    )
    index = CardIndex(load_cards(path), FakeEmbedder(), cache_dir=tmp_path)
    reply = CardsDemo(index, min_score=0.9).reply("Когда обед?")
    assert reply.refused and reply.text == f"{DEMO_NOTICE}\n\n{REFUSAL}"
    reply = CardsDemo(index, min_score=0.9).reply("Где взять бланк?")
    assert [hit.card.id for hit in reply.hits] == ["permit", "timing"]
    assert "Бланк можно получить на почте." in reply.text
    assert "Проверьте дату подачи." in reply.text
    assert "Источники" not in reply.text
    strict_reply = CardsDemo(index, min_score=1.0).reply("Где взять бланк?")
    assert [hit.card.id for hit in strict_reply.hits] == ["permit"]
