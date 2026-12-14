from datetime import date

import pytest

from messina_info.context import build_context
from messina_info.experience_cards import CardDocument, CardResult, ExperienceCardRetriever, card_text
from messina_info.followup import ContextualQuery
from messina_info.intent_retrieval import IntentHit, IntentRankings
from messina_info.intents import load_intents
from messina_info.llm import StructuredResponse
from messina_info.rag import AnswerSource, RAGService
from messina_info.telegram_bot import format_chat_result
from tests.test_intents import intent_data, write_intents
from tests.test_rag import FakeLLM, FakeReranker, _index
from tests.test_telegram_bot import _result

TODAY = date(2026, 12, 14)


@pytest.fixture
def cards(tmp_path):
    return load_intents(write_intents(
        tmp_path / "cards.jsonl",
        intent_data(intent_id="renewal", title="Документы для продления ВНЖ", status="student_experience",
                    source_urls=[], answer="Ричевута, контракт, фото 3×4, страховка.", confirmations=6,
                    first_seen="2025-10-01", last_seen="2026-01-02", valid_for_academic_year="2025/26", valid_until="2026-06-30"),
        intent_data(intent_id="fees", title="Пошлина", status="needs_answer", source_urls=[], answer=None),
        intent_data(intent_id="docs", title="Документы"),
    ))


class FakeIndex:
    def __init__(self, hits, cosine=None):
        self.hits, self.calls, self.cosine = hits, [], cosine or {}

    def max_cosine(self, question):
        return self.cosine

    def rank(self, question, *, include_baselines, k):
        self.calls.append((question, include_baselines, k))
        return IntentRankings({"hybrid": tuple(self.hits)}, {})


def _by_id(cards):
    return {card.intent_id: card for card in cards}


def test_retriever_keeps_answered_cards_above_threshold(cards):
    by_id = _by_id(cards)
    index = FakeIndex([IntentHit(by_id["fees"], .95), IntentHit(by_id["renewal"], .9),
                       IntentHit(by_id["docs"], .7), IntentHit(by_id["docs"], .5)])
    retriever = ExperienceCardRetriever(cards, index, min_score=.6, max_cards=2)
    found = retriever.search("что нужно для продления внж", today=TODAY)
    assert [result.document.card_id for result in found] == ["renewal", "docs"]
    assert index.calls == [("что нужно для продления внж", False, 5)]
    assert len({result.document.message_id for result in found}) == 2
    assert all(result.document.message_id < 0 for result in found)
    assert ExperienceCardRetriever(cards, index, min_score=.99).search("q", today=TODAY) == []


def test_card_text_is_labelled_dated_and_warns_when_stale(cards):
    text = card_text(_by_id(cards)["renewal"], TODAY)
    assert "опыт студентов из группы, неофициально" in text
    assert "2026-01-02" in text and "2025/26" in text and "Подтверждений в группе: 6" in text
    assert "могла устареть" in text
    assert "могла устареть" not in card_text(_by_id(cards)["renewal"], date(2026, 1, 3))


def _card(card_id="renewal", message_id=-1, text="Ответ: ричевута и фото 3×4."):
    return CardResult(CardDocument(card_id, 0, message_id, "2026-01-02", "ru", "", text), .9)


def test_context_labels_cards_and_keeps_channel_ids():
    channel = _index().search("q", k=1)
    bundle = build_context([_card()] + list(channel), max_sources=2)
    assert [source.source_id for source in bundle.sources] == ["card-renewal", "tg-100-7"]
    assert [source.kind for source in bundle.sources] == ["student_experience", "channel"]
    assert "BEGIN UNTRUSTED STUDENT EXPERIENCE CARD (UNOFFICIAL GROUP ANSWERS) card-renewal" in bundle.text
    assert "BEGIN UNTRUSTED TELEGRAM SOURCE tg-100-7" in bundle.text


class FakeCards:
    def __init__(self, results=(), error=None):
        self.results, self.error, self.calls = list(results), error, []

    def search(self, query, *, today):
        self.calls.append((query, today))
        if self.error:
            raise self.error
        return self.results


def _answer(llm, cards, monkeypatch, top_k=1):
    monkeypatch.setattr("messina_info.rag.contextual_rerank_search",
                        lambda index, *a, **k: index.search("q", k=1))
    service = RAGService(_index(), llm, reranker=FakeReranker(), today=lambda: TODAY, experience_cards=cards)
    return service.answer_contextual(ContextualQuery("продление внж", "продление внж", (), False), "ru", top_k=top_k)


def test_card_is_added_to_context_and_can_be_cited(monkeypatch):
    llm = FakeLLM(StructuredResponse(answerable=True, answer="По опыту студентов: ричевута и фото 3×4.",
                                     cited_source_ids=["card-renewal"], reason="card"))
    cards = FakeCards([_card()])
    result = _answer(llm, cards, monkeypatch)
    assert result.status == "answered"
    assert result.sources[0].source_id == "card-renewal" and result.sources[0].kind == "student_experience"
    assert cards.calls == [("продление внж", TODAY)]
    system, prompt = llm.calls[0]
    assert "по опыту студентов из группы" in system and "prefer the\nchannel source" in system
    assert "card-renewal" in prompt and "tg-100-7" in prompt  # card does not push out the channel post


def test_card_facts_are_still_validated(monkeypatch):
    llm = FakeLLM(StructuredResponse(answerable=True, answer="Нужно 500 € на счёте.",
                                     cited_source_ids=["card-renewal"], reason="card"))
    assert _answer(llm, FakeCards([_card()]), monkeypatch).technical_reason == "unsupported_factual_claim"


def test_card_failure_degrades_to_channel_only(monkeypatch):
    llm = FakeLLM(StructuredResponse(answerable=True, answer="Answer", cited_source_ids=["tg-100-7"], reason="ok"))
    result = _answer(llm, FakeCards(error=RuntimeError("index")), monkeypatch)
    assert result.status == "answered" and "card-" not in llm.calls[0][1]


def test_reply_marks_card_sources_without_fake_links():
    card = AnswerSource("card-renewal", 0, -1, "2026-01-02", "ru", "", "student_experience")
    post = AnswerSource("tg-1-2", 1, 2, None, "ru", "https://t.me/MessinaInfo/2")
    text = format_chat_result(_result(sources=(card, post)), "ru")
    assert "• опыт студентов из группы (неофициально)" in text and "• https://t.me/MessinaInfo/2" in text
    assert format_chat_result(_result(sources=(card,)), "en").endswith("students' experience from the group (unofficial)")


def test_default_experience_catalogues_load_together():
    from messina_info.bot_settings import DEFAULT_EXPERIENCE_CARDS
    from messina_info.experience_cards import usable
    from messina_info.intents import load_catalogues
    if not all(path.exists() for path in DEFAULT_EXPERIENCE_CARDS):
        pytest.skip("private data/ catalogues are not in git")
    cards = load_catalogues(DEFAULT_EXPERIENCE_CARDS)
    contacts = [card for card in cards if card.topic == "contacts"]
    assert len(contacts) >= 10 and all(usable(card) for card in contacts)
    # Contacts are organisations only: no private mobile numbers (+39 3xx) of students or drivers.
    import re
    assert not any(re.search(r"\+?39\s?3\d{2}", card.answer) for card in contacts)


def test_cosine_gate_drops_semantically_distant_cards(cards):
    by_id = _by_id(cards)
    index = FakeIndex([IntentHit(by_id["renewal"], .99), IntentHit(by_id["docs"], .95)],
                      cosine={"renewal": .91, "docs": .80})
    found = ExperienceCardRetriever(cards, index, min_cosine=.85).search("q", today=TODAY)
    assert [result.document.card_id for result in found] == ["renewal"]
    assert len(ExperienceCardRetriever(cards, index).search("q", today=TODAY)) == 2  # gate off by default


class _Embedder:
    model_name = "fake-cosine"
    dimension = 2

    def encode(self, texts):
        import numpy as np
        return np.array([[1.0, 0.0] if "внж" in text else [0.0, 1.0] for text in texts])


def test_intent_index_max_cosine_is_per_intent(cards, tmp_path):
    from messina_info.intent_retrieval import IntentIndex
    usable_cards = [card for card in cards if card.answer]
    renewal = usable_cards[0].__class__(**{**usable_cards[0].__dict__, "examples": ("продление внж", "вопрос")})
    index = IntentIndex([renewal, usable_cards[1]], _Embedder(), cache_dir=tmp_path)
    best = index.max_cosine("внж")
    assert best["renewal"] == pytest.approx(1.0) and best["docs"] == pytest.approx(0.0)


class QueryCards:
    """Returns a different card per query text, like a real BM25+E5 index."""

    max_cards = 2

    def __init__(self, by_query):
        self.by_query, self.calls = by_query, []

    def search(self, query, *, today):
        self.calls.append(query)
        return self.by_query.get(query, [])


def test_cards_are_searched_with_original_and_rewritten_query(monkeypatch):
    # Group eval run5: the interpreter rewrote "Где сделать фото 3х4" in English,
    # so a Russian card was only found by the user's own words.
    photo, other, weak = _card_result("photo", 0.99), _card_result("other", 0.95), _card_result("weak", 0.5)
    cards = QueryCards({"где сделать фото 3х4": [photo, weak], "Where can I take 3x4 photos?": [other, weak]})
    monkeypatch.setattr("messina_info.rag.contextual_rerank_search", lambda index, *a, **k: index.search("q", k=1))
    llm = FakeLLM(StructuredResponse(answerable=False, answer=None, cited_source_ids=[], reason="none"))
    service = RAGService(_index(), llm, reranker=FakeReranker(), today=lambda: TODAY, experience_cards=cards)
    service.answer_contextual(
        ContextualQuery("где сделать фото 3х4", "Where can I take 3x4 photos?", (), False), "ru", top_k=1)
    assert cards.calls == ["где сделать фото 3х4", "Where can I take 3x4 photos?"]
    prompt = llm.calls[0][1]
    assert "card-photo" in prompt and "card-other" in prompt and "card-weak" not in prompt


def _card_result(card_id, score):
    message_id = {"photo": -11, "other": -12, "weak": -13}[card_id]
    return CardResult(CardDocument(card_id, 0, message_id, "2026-01-02", "ru", "", f"Ответ {card_id}."), score)
