"""Student-experience cards as an extra, clearly labelled RAG source.

The channel covers official news well but rarely answers everyday group
questions (residence permit renewal, Questura, documents). The intent cards in
data/intents_*_v1.jsonl summarise what students answered each other in the
group. This module retrieves the best matching cards so the channel bot can cite
them next to channel posts, always marked as unofficial student experience.

No LLM call is added: retrieval is the same local hybrid (E5 + BM25) ranking the
cards demo uses, so the extra cost is one local query embedding.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from .intent_retrieval import IntentIndex
from .intents import Intent


EXPERIENCE_KIND = "student_experience"
DEFAULT_MIN_SCORE = 0.6
DEFAULT_MAX_CARDS = 2
# Off-topic group questions still get a hybrid top hit near 1, so a card must
# also be semantically close. None disables the gate.
DEFAULT_MIN_COSINE: float | None = None
_USABLE = {"official", "student_experience"}


@dataclass(frozen=True)
class CardDocument:
    """Duck-types the fields build_context reads from a retrieval document."""

    card_id: str
    channel_id: int
    message_id: int
    date: str | None
    language: str
    source_url: str
    text: str
    kind: str = EXPERIENCE_KIND


@dataclass(frozen=True)
class CardResult:
    document: CardDocument
    score: float


def usable(intent: Intent) -> bool:
    return intent.answer is not None and intent.status in _USABLE


def card_text(intent: Intent, today: date) -> str:
    """Self-contained card text; every fact the model may cite is in it."""

    status = "официальная информация" if intent.status == "official" else (
        "опыт студентов из группы, неофициально")
    lines = [
        f"Вопрос: {intent.title}",
        f"Ответ: {intent.answer}",
        f"Статус: {status}",
        f"Подтверждений в группе: {intent.confirmations}",
        f"Последнее упоминание в группе: {intent.last_seen.isoformat()}",
    ]
    if intent.valid_for_academic_year:
        lines.append(f"Учебный год: {intent.valid_for_academic_year}")
    if intent.valid_until is not None and intent.valid_until < today:
        lines.append("Внимание: информация могла устареть.")
    return "\n".join(lines)


class ExperienceCardRetriever:
    def __init__(
        self,
        intents: Sequence[Intent],
        index: IntentIndex,
        *,
        min_score: float = DEFAULT_MIN_SCORE,
        max_cards: int = DEFAULT_MAX_CARDS,
        min_cosine: float | None = DEFAULT_MIN_COSINE,
    ) -> None:
        if not 0 <= min_score <= 2 or max_cards < 1 or (min_cosine is not None and not -1 <= min_cosine <= 1):
            raise ValueError("invalid experience card limits")
        self.index = index
        self.min_score = min_score
        self.min_cosine = min_cosine
        self.max_cards = max_cards
        # Negative message ids never collide with channel posts in build_context.
        self._ids = {intent.intent_id: -(number + 1) for number, intent in enumerate(intents)}

    def search(self, query: str, *, today: date) -> list[CardResult]:
        rankings = self.index.rank(query, include_baselines=False, k=self.max_cards + 3)
        cosine = self.index.max_cosine(query) if self.min_cosine is not None else {}
        results: list[CardResult] = []
        for hit in rankings.rankings["hybrid"]:
            if len(results) >= self.max_cards or hit.score < self.min_score:
                break
            intent = hit.intent
            if not usable(intent) or intent.intent_id not in self._ids:
                continue
            if self.min_cosine is not None and cosine.get(intent.intent_id, -1.0) < self.min_cosine:
                continue
            results.append(CardResult(
                CardDocument(
                    card_id=intent.intent_id,
                    channel_id=0,
                    message_id=self._ids[intent.intent_id],
                    date=intent.last_seen.isoformat(),
                    language=intent.language,
                    source_url=intent.source_urls[0] if intent.source_urls else "",
                    text=card_text(intent, today),
                ),
                hit.score,
            ))
        return results


def build_experience_retriever(
    intents: Sequence[Intent], embedder, *, min_score: float = DEFAULT_MIN_SCORE,
    max_cards: int = DEFAULT_MAX_CARDS, min_cosine: float | None = DEFAULT_MIN_COSINE,
) -> ExperienceCardRetriever | None:
    cards = [intent for intent in intents if usable(intent)]
    if not cards:
        return None
    return ExperienceCardRetriever(cards, IntentIndex(cards, embedder),
                                   min_score=min_score, max_cards=max_cards, min_cosine=min_cosine)
