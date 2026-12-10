"""Validation for the draft intent catalogue."""

from __future__ import annotations

import json
import os
import re
from dataclasses import MISSING, dataclass, fields
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from .config import PROJECT_ROOT


DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_INTENTS_PATH = DATA_DIR / "intents_permesso_v1.jsonl"
IntentStatus = Literal["official", "student_experience", "unverified", "needs_answer"]
_INTENT_ID = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Intent:
    intent_id: str
    topic: str
    intent_type: str
    title: str
    answer: str | None
    status: IntentStatus
    source_urls: tuple[str, ...]
    confirmations: int
    first_seen: date
    last_seen: date
    valid_for_academic_year: str | None
    language: str
    supporting_message_ids: tuple[str, ...]
    examples: tuple[str, ...]
    not_confused_with: tuple[str, ...]
    clarifying_question: str | None
    existing_card_id: str | None
    sample_replies: tuple[str, ...]
    checked_at: date | None = None  # when the answer was last compared with its sources
    valid_until: date | None = None  # after this day the answer is shown with a staleness warning


_FIELDS = {field.name for field in fields(Intent)}
_REQUIRED_FIELDS = {field.name for field in fields(Intent) if field.default is MISSING}


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_intent(row: object) -> Intent:
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    if missing := _REQUIRED_FIELDS - row.keys():
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    if row.keys() - _FIELDS:
        raise ValueError("unknown fields")

    for name in ("intent_id", "topic", "intent_type", "title", "language"):
        if not _nonempty(row[name]):
            raise ValueError(f"{name} must be a non-empty string")
    for name in ("answer", "valid_for_academic_year", "clarifying_question", "existing_card_id"):
        if row[name] is not None and not _nonempty(row[name]):
            raise ValueError(f"{name} must be a non-empty string or null")
    for name in ("source_urls", "supporting_message_ids", "examples", "not_confused_with", "sample_replies"):
        values = row[name]
        if not isinstance(values, list) or any(not _nonempty(value) for value in values):
            raise ValueError(f"{name} must be an array of non-empty strings")
        row[name] = tuple(values)
    if not _INTENT_ID.fullmatch(row["intent_id"]):
        raise ValueError("invalid intent_id format")
    if any(not _INTENT_ID.fullmatch(ref) for ref in row["not_confused_with"]):
        raise ValueError("invalid not_confused_with id format")
    if not row["examples"]:
        raise ValueError("examples must be non-empty")

    status = row["status"]
    if status not in ("official", "student_experience", "unverified", "needs_answer"):
        raise ValueError("unknown intent status")
    if status == "needs_answer" and row["answer"] is not None:
        raise ValueError("needs_answer requires answer to be null")
    if status == "official" and not row["source_urls"]:
        raise ValueError("official requires at least one source URL")
    for url in row["source_urls"]:
        try:
            parsed = urlsplit(url)
            if parsed.scheme in ("http", "https") and parsed.hostname:
                continue
        except ValueError:
            pass
        raise ValueError("source_urls must contain absolute HTTP or HTTPS URLs")

    if type(row["confirmations"]) is not int or row["confirmations"] < 0:
        raise ValueError("confirmations must be a non-negative integer")
    for name in ("first_seen", "last_seen"):
        try:
            parsed_date = date.fromisoformat(row[name])
            if parsed_date.isoformat() != row[name]:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a date in YYYY-MM-DD format") from None
        row[name] = parsed_date
    if row["first_seen"] > row["last_seen"]:
        raise ValueError("first_seen must be on or before last_seen")
    for name in ("checked_at", "valid_until"):
        value = row.get(name)
        if value is None:
            continue
        try:
            parsed_date = date.fromisoformat(value)
            if parsed_date.isoformat() != value:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a date in YYYY-MM-DD format or null") from None
        row[name] = parsed_date
    return Intent(**row)


def load_intents(path: Path = DEFAULT_INTENTS_PATH) -> tuple[Intent, ...]:
    """Validate each row and cross-reference without exposing example text in errors."""
    intents: dict[str, tuple[int, Intent]] = {}
    try:
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    intent = _parse_intent(json.loads(line))
                    if intent.intent_id in intents:
                        raise ValueError("duplicate intent id")
                except ValueError as exc:
                    detail = "invalid JSON" if isinstance(exc, json.JSONDecodeError) else str(exc)
                    raise ValueError(f"{path}:{line_number}: {detail}") from None
                intents[intent.intent_id] = (line_number, intent)
    except (OSError, UnicodeError):
        raise ValueError(f"Cannot read intents JSONL: {path}") from None
    if not intents:
        raise ValueError(f"Intents JSONL is empty: {path}")
    for line_number, intent in intents.values():
        for ref in intent.not_confused_with:
            if ref not in intents:
                raise ValueError(f"{path}:{line_number}: unknown not_confused_with intent id: {ref}")
    return tuple(intent for _, intent in intents.values())


def split_intent_paths(raw: str | Path) -> tuple[Path, ...]:
    """Split a path setting; several catalogues are separated by os.pathsep (";" on Windows)."""
    paths = tuple(Path(part.strip()) for part in str(raw).split(os.pathsep) if part.strip())
    if not paths:
        raise ValueError("No intent catalogue paths given")
    return paths


def load_catalogues(paths: Path | Sequence[Path]) -> tuple[Intent, ...]:
    """Load one or several catalogues as one; intent ids must be unique across files."""
    merged: dict[str, Intent] = {}
    for path in (paths,) if isinstance(paths, Path) else paths:
        for intent in load_intents(path):
            if intent.intent_id in merged:
                raise ValueError(f"{path}: intent id already used in another catalogue: {intent.intent_id}")
            merged[intent.intent_id] = intent
    if not merged:
        raise ValueError("No intent catalogue paths given")
    return tuple(merged.values())
