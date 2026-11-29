"""Opt-in retrieval and extractive replies for draft knowledge cards."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .config import PROJECT_ROOT
from .embeddings import EmbeddingProvider, normalize_vectors, prepare_e5_passages, prepare_e5_queries
from .knowledge_cards import KnowledgeCard


DEFAULT_CARDS_PATH = Path("data/cards/cards_permesso_draft.jsonl")
CARDS_PATH_ENV = "MESSINA_CARDS_PATH"
CARDS_THRESHOLD_ENV = "MESSINA_CARDS_MIN_SCORE"
DEFAULT_MIN_SCORE = 0.85
CACHE_DIR = PROJECT_ROOT / "data" / "card_embeddings"
CLOSE_SCORE_GAP = 0.02
DEMO_NOTICE = "ДЕМО: данные черновые и ещё не проверены."
REFUSAL = "У меня нет проверенной информации по этому вопросу. Спросите в студенческой группе или обратитесь в Questura."
STATUS_LABELS = {
    "official": "Официальная информация",
    "student_experience": "По опыту студентов, не официально",
    "unverified": "Не проверено, уточните в Questura",
}
_CARD_FIELDS = {field.name for field in fields(KnowledgeCard)}


def _parse_card(row: object) -> KnowledgeCard:
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    missing = _CARD_FIELDS - row.keys()
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    if row.keys() - _CARD_FIELDS:
        raise ValueError("unknown fields")

    for name in ("id", "topic", "question", "answer", "status", "language"):
        if not isinstance(row[name], str) or not row[name].strip():
            raise ValueError(f"{name} must be a non-empty string")
    year = row["valid_for_academic_year"]
    if year is not None and (not isinstance(year, str) or not year.strip()):
        raise ValueError("valid_for_academic_year must be a non-empty string or null")
    for name in ("source_urls", "supporting_message_ids"):
        items = row[name]
        if not isinstance(items, list) or any(not isinstance(item, str) or not item.strip() for item in items):
            raise ValueError(f"{name} must be an array of non-empty strings")
        row[name] = tuple(items)
    for name in ("first_seen", "last_seen"):
        try:
            parsed = date.fromisoformat(row[name])
            if parsed.isoformat() != row[name]:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a date in YYYY-MM-DD format") from None
        row[name] = parsed
    return KnowledgeCard(**row)


def load_cards(path: Path) -> tuple[KnowledgeCard, ...]:
    """Read the complete file or fail with its path and the invalid line number."""
    cards = []
    ids = set()
    try:
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    card = _parse_card(json.loads(line))
                    if card.id in ids:
                        raise ValueError("duplicate card id")
                except ValueError as exc:
                    detail = "invalid JSON" if isinstance(exc, json.JSONDecodeError) else str(exc)
                    raise ValueError(f"{path}:{number}: {detail}") from None
                ids.add(card.id)
                cards.append(card)
    except (OSError, UnicodeError):
        raise ValueError(f"Cannot read cards JSONL: {path}") from None
    if not cards:
        raise ValueError(f"Cards JSONL is empty: {path}")
    return tuple(cards)


def parse_min_score(raw: str | float) -> float:
    try:
        score = float(raw)
    except (TypeError, ValueError):
        score = math.nan
    if not -1 <= score <= 1:
        raise ValueError(f"{CARDS_THRESHOLD_ENV} must be a cosine score between -1 and 1")
    return score


def cached_embeddings(
    texts: Sequence[str], embedder: EmbeddingProvider, cache_dir: Path, *, namespace: str,
) -> np.ndarray:
    identity = json.dumps([namespace, embedder.model_name, texts], ensure_ascii=False)
    key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{key}.npy"
    try:
        return normalize_vectors(np.load(cache_file, allow_pickle=False), expected_rows=len(texts))
    except (OSError, ValueError, EOFError):
        pass

    vectors = normalize_vectors(embedder.encode(texts), expected_rows=len(texts))
    cache_dir.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            np.save(stream, vectors, allow_pickle=False)
        temp_path.replace(cache_file)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return vectors


@dataclass(frozen=True)
class CardHit:
    card: KnowledgeCard
    score: float


class CardIndex:
    def __init__(
        self, cards: Sequence[KnowledgeCard], embedder: EmbeddingProvider, *, cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.cards = tuple(cards)
        self._embedder = embedder
        passages = prepare_e5_passages([f"{card.question}\n{card.answer}" for card in self.cards])
        self._vectors = cached_embeddings(passages, embedder, cache_dir, namespace="cards-e5-v1")

    def search_many(self, questions: Sequence[str], *, k: int) -> list[tuple[CardHit, ...]]:
        if k < 1:
            raise ValueError("k must be positive")
        if not questions:
            return []
        queries = prepare_e5_queries(questions)
        vectors = normalize_vectors(self._embedder.encode(queries), expected_rows=len(queries))
        scores = np.clip(vectors @ self._vectors.T, -1, 1)
        return [
            tuple(CardHit(self.cards[i], float(row[i])) for i in np.argsort(-row, kind="stable")[:k])
            for row in scores
        ]


def _format_card(card: KnowledgeCard) -> str:
    date_range = f"{card.first_seen:%d.%m.%Y} — {card.last_seen:%d.%m.%Y}"
    text = f"{card.answer}\n\n{STATUS_LABELS[card.status]}\nпо сообщениям за {date_range}"
    if card.source_urls:
        text += "\nИсточники\n" + "\n".join(card.source_urls)
    return text


@dataclass(frozen=True)
class CardsReply:
    text: str
    hits: tuple[CardHit, ...]
    refused: bool = False


class CardsDemo:
    def __init__(self, index: CardIndex, min_score: float = DEFAULT_MIN_SCORE) -> None:
        self.index = index
        self.min_score = parse_min_score(min_score)

    def reply(self, question: str) -> CardsReply:
        hits, = self.index.search_many([question], k=2)
        best = hits[0]
        if best.score < self.min_score:
            return CardsReply(f"{DEMO_NOTICE}\n\n{REFUSAL}", (best,), refused=True)
        cutoff = max(self.min_score, best.score - CLOSE_SCORE_GAP)
        selected = tuple(hit for hit in hits if hit.score >= cutoff)
        answers = "\n\n────────\n\n".join(_format_card(hit.card) for hit in selected)
        return CardsReply(f"{DEMO_NOTICE}\n\n{answers}", selected)
