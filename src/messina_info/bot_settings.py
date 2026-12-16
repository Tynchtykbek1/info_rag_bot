"""Environment settings and dependency factory for the local Telegram bot."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .cards_demo import CARDS_PATH_ENV, CARDS_THRESHOLD_ENV
from .chat import ChatService
from .embeddings import DEFAULT_EMBEDDING_MODEL, EMBEDDING_MODEL_ENV, SentenceTransformerEmbeddingProvider
from .intent_demo import (
    DEFAULT_MIN_MARGIN, DEFAULT_MIN_SCORE, INTENT_EMBEDDING_MODEL_ENV, INTENTS_PATH_ENV, MIN_MARGIN_ENV,
    MIN_SCORE_ENV, RETRIEVAL_ENV, SELECTOR_CHOICES, SELECTOR_ENV, default_thresholds, parse_threshold,
)
from .intent_retrieval import RETRIEVAL_METHODS
from .experience_cards import DEFAULT_MIN_SCORE as EXPERIENCE_MIN_SCORE, build_experience_retriever
from .intents import DATA_DIR, DEFAULT_INTENTS_PATH, load_catalogues, split_intent_paths
from .llm import DEFAULT_GEMINI_MODEL, GEMINI_MODEL_ENV, GeminiProvider
from .interpreter import GeminiMessageInterpreter
from .rag import RAGService
from .reranking import DEFAULT_ONNX_FILE, DEFAULT_RERANKER_MODEL, ONNXCrossEncoderReranker
from .retrieval import load_retrieval_index


@dataclass(frozen=True)
class BotSettings:
    telegram_token: str = field(repr=False)
    database_path: Path
    index_path: Path
    embedding_model: str
    gemini_model: str
    gemini_timeout_seconds: float
    reranker_model: str
    reranker_backend: str
    reranker_provider: str
    reranker_file: str | None
    candidate_k: int
    reranker_batch_size: int
    # Student-experience cards cited next to channel posts; empty disables them.
    experience_cards_paths: tuple[Path, ...] = ()
    experience_min_score: float = EXPERIENCE_MIN_SCORE


@dataclass(frozen=True)
class CardsBotSettings:
    telegram_token: str = field(repr=False)
    cards_paths: tuple[Path, ...]
    embedding_model: str
    min_score: float
    min_margin: float = DEFAULT_MIN_MARGIN
    selector: str = "top1"
    allowed_users: frozenset[int] = frozenset()  # empty: everyone
    retrieval_method: str = "rrf"


def _text(values: Mapping[str, str], name: str, default: str | None = None) -> str:
    value = values.get(name, default)
    if not isinstance(value, str):
        raise ValueError(f"{name} must not be empty")
    if not value.strip() and default is not None:
        value = default
    if not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value.strip()


def _positive_int(values: Mapping[str, str], name: str, default: int) -> int:
    raw = values.get(name, str(default))
    if not isinstance(raw, str) or re.fullmatch(r"[0-9]+", raw.strip()) is None:
        raise ValueError(f"{name} must be a positive integer")
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(values: Mapping[str, str], name: str, default: float) -> float:
    raw = values.get(name, str(default))
    if not isinstance(raw, str):
        raise ValueError(f"{name} must be a positive number")
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


def _user_ids(values: Mapping[str, str], name: str) -> frozenset[int]:
    raw = values.get(name, "")
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if any(re.fullmatch(r"[0-9]+", part) is None for part in parts):
        raise ValueError(f"{name} must be a comma-separated list of numeric Telegram user ids")
    return frozenset(int(part) for part in parts)


EXPERIENCE_CARDS_ENV = "MESSINA_EXPERIENCE_CARDS"
DEFAULT_EXPERIENCE_CARDS = (DATA_DIR / "intents_permesso_v1.jsonl", DATA_DIR / "intents_scholarship_v1.jsonl",
                            DATA_DIR / "intents_contacts_v1.jsonl", DATA_DIR / "intents_gaps_v1.jsonl")


def _experience_paths(values: Mapping[str, str]) -> tuple[Path, ...]:
    raw = values.get(EXPERIENCE_CARDS_ENV)
    if raw is None or not raw.strip():
        # data/ is not in git: use whichever local catalogues exist.
        return tuple(path for path in DEFAULT_EXPERIENCE_CARDS if path.exists())
    if raw.strip().lower() == "none":
        return ()
    return split_intent_paths(raw)


def load_bot_settings(environ: Mapping[str, str] | None = None) -> BotSettings | CardsBotSettings:
    values = os.environ if environ is None else environ
    token = _text(values, "TELEGRAM_BOT_TOKEN")
    mode = _text(values, "BOT_MODE", "channel")
    if mode == "cards":
        selector = _text(values, SELECTOR_ENV, "top1")
        if selector not in SELECTOR_CHOICES:
            raise ValueError(f"{SELECTOR_ENV} must be top1 or llm")
        method = _text(values, RETRIEVAL_ENV, "rrf")
        if method not in RETRIEVAL_METHODS:
            raise ValueError(f"{RETRIEVAL_ENV} must be one of {', '.join(RETRIEVAL_METHODS)}")
        default_score, default_margin = default_thresholds(method)
        return CardsBotSettings(
            telegram_token=token,
            cards_paths=split_intent_paths(
                _text(values, INTENTS_PATH_ENV, values.get(CARDS_PATH_ENV) or str(DEFAULT_INTENTS_PATH))),
            embedding_model=_text(values, INTENT_EMBEDDING_MODEL_ENV,
                                  values.get(EMBEDDING_MODEL_ENV) or DEFAULT_EMBEDDING_MODEL),
            min_score=parse_threshold(_text(values, MIN_SCORE_ENV, values.get(CARDS_THRESHOLD_ENV) or str(default_score))),
            min_margin=parse_threshold(_text(values, MIN_MARGIN_ENV, str(default_margin))),
            selector=selector,
            allowed_users=_user_ids(values, "MESSINA_ALLOWED_USERS"),
            retrieval_method=method,
        )
    if mode != "channel":
        raise ValueError("BOT_MODE must be channel or cards")
    backend = _text(values, "MESSINA_RERANKER_BACKEND", "onnx")
    if backend not in {"onnx", "torch"}:
        raise ValueError("MESSINA_RERANKER_BACKEND must be onnx or torch")
    reranker_file_value = values.get("MESSINA_RERANKER_FILE", DEFAULT_ONNX_FILE)
    if not isinstance(reranker_file_value, str):
        raise ValueError("MESSINA_RERANKER_FILE must be a string")
    reranker_file = reranker_file_value.strip() or None
    return BotSettings(
        telegram_token=token,
        database_path=Path(_text(values, "MESSINA_DATABASE_PATH", "messina.db")),
        index_path=Path(_text(values, "MESSINA_INDEX_PATH", ".retrieval-index")),
        embedding_model=_text(values, EMBEDDING_MODEL_ENV, DEFAULT_EMBEDDING_MODEL),
        gemini_model=_text(values, GEMINI_MODEL_ENV, DEFAULT_GEMINI_MODEL),
        gemini_timeout_seconds=_positive_float(values, "MESSINA_GEMINI_TIMEOUT_SECONDS", 30.0),
        reranker_model=_text(values, "MESSINA_RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
        reranker_backend=backend,
        reranker_provider=_text(values, "MESSINA_RERANKER_PROVIDER", "CPUExecutionProvider"),
        reranker_file=reranker_file,
        candidate_k=_positive_int(values, "MESSINA_CANDIDATE_K", 15),
        reranker_batch_size=_positive_int(values, "MESSINA_RERANKER_BATCH_SIZE", 8),
        experience_cards_paths=_experience_paths(values),
        experience_min_score=parse_threshold(
            _text(values, "MESSINA_EXPERIENCE_MIN_SCORE", str(EXPERIENCE_MIN_SCORE))),
    )


def create_chat_service(settings: BotSettings) -> ChatService:
    embedding = SentenceTransformerEmbeddingProvider(settings.embedding_model)
    try:
        index = load_retrieval_index(
            settings.index_path, embedding, expected_model=settings.embedding_model
        )
    except Exception as exc:
        raise RuntimeError(f"Cannot load retrieval index from {settings.index_path}") from exc
    reranker = ONNXCrossEncoderReranker(
        settings.reranker_model,
        backend=settings.reranker_backend,
        provider=settings.reranker_provider,
        file_name=settings.reranker_file,
    )
    llm = GeminiProvider(
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
    )
    experience = None
    if settings.experience_cards_paths:
        experience = build_experience_retriever(
            load_catalogues(settings.experience_cards_paths), embedding,
            min_score=settings.experience_min_score,
        )
    rag = RAGService(
        index,
        llm,
        reranker=reranker,
        candidate_k=settings.candidate_k,
        reranker_batch_size=settings.reranker_batch_size,
        experience_cards=experience,
    )
    return ChatService(settings.database_path, rag,
                       interpreter=GeminiMessageInterpreter(llm))
