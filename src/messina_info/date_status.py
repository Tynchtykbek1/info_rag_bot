"""Deterministic deadline status for dates in generated answers.

The model often says a date "has already passed" when it is still ahead, or
drops the note for a deadline that is already over. This module compares each
full date in the answer with TODAY and fixes the status words next to it. It
never adds, removes or changes a date, so factual validation is unaffected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from .factual_validation import _DAY_MONTH, _MONTH_DAY, _MONTH_NUMBER, _NUMERIC_DATE


@dataclass(frozen=True)
class DateStatusResult:
    text: str
    corrections: tuple[str, ...]


@dataclass(frozen=True)
class _Span:
    start: int
    end: int


@dataclass(frozen=True)
class _Date(_Span):
    value: date


@dataclass(frozen=True)
class _Marker(_Span):
    past: bool
    replacement: str


# Russian verbs of "passing" for a date or deadline, with their gender forms.
_RU_VERB = r"(?:прош(?:ёл|ел|ла|ло|ли)|ист[её]к|истекл[аои]|наступил[аои]?|(?:закончил|завершил)(?:ся|ась|ось|ись))"
_RU_NOT_PAST = re.compile(rf"(?<!\w)(?:ещё|еще)\s+не\s+(?P<verb>{_RU_VERB})(?!\w)", re.I)
_RU_PAST = re.compile(
    rf"(?<!\w)уже\s+(?P<verb>{_RU_VERB})(?:\s+или\s+ид[её]т)?(?!\w)"
    rf"|(?<=дедлайн\s)(?P<verb2>{_RU_VERB})(?!\w)|(?<=срок\s)(?P<verb3>{_RU_VERB})(?!\w)",
    re.I,
)
_EN_NOT_PAST = re.compile(r"(?<!\w)(?:has|have)\s+not\s+(?:yet\s+)?passed(?:\s+yet)?(?!\w)|(?<!\w)not\s+yet\s+passed(?!\w)", re.I)
_EN_PAST = re.compile(r"(?<!\w)(?:has|have)\s+(?:already\s+)?passed(?!\w)|(?<!\w)already\s+passed(?!\w)", re.I)

_DEADLINE_CONTEXT = {
    "ru": re.compile(r"(?<!\w)(?:до|дедлайн\w*|срок\w*|подать|подач\w*|оплат\w*|крайн\w*)(?!\w)", re.I),
    "en": re.compile(r"(?<!\w)(?:by|until|deadline\w*|due|apply|submit\w*)(?!\w)", re.I),
}
_PAST_NOTE = {"ru": " (уже прошло)", "en": " (already passed)"}
_DATE_TAIL = re.compile(r"(?:\s*(?:года|год|г\.)(?!\w))?(?:,?\s*(?:в|at|alle)?\s*\d{1,2}[:.]\d{2}(?!\d)(?!\.\d))?", re.I)
# A start date ("с 16 ноября", "from 1 May") is not a deadline.
_START_BEFORE = re.compile(r"(?<!\w)(?:с|со|from|since|dal|dall')\s*$", re.I)
_SENTENCE_END = re.compile(r"\n|(?<=[.!?])\s+(?=[A-ZА-ЯЁ«\"(•\-–—\d])")


def _dates(text: str) -> list[_Date]:
    found: list[_Date] = []

    def add(match: re.Match[str], day: str, month: int, year: str) -> None:
        if any(match.start() < item.end and match.end() > item.start for item in found):
            return
        try:
            value = date(int(year), month, int(day))
        except ValueError:
            return
        end = match.end()
        tail = _DATE_TAIL.match(text, end)
        if tail and tail.end() > end:
            end = tail.end()
        found.append(_Date(match.start(), end, value))

    for match in _NUMERIC_DATE.finditer(text):
        add(match, match[1], int(match[2]), match[3])
    for match in _DAY_MONTH.finditer(text):
        add(match, match[1], _MONTH_NUMBER[match[2].casefold()], match[3])
    for match in _MONTH_DAY.finditer(text):
        add(match, match[2], _MONTH_NUMBER[match[1].casefold()], match[3])
    return sorted(found, key=lambda item: item.start)


def _markers(text: str) -> list[_Marker]:
    markers: list[_Marker] = []

    def free(match: re.Match[str]) -> bool:
        return not any(match.start() < m.end and match.end() > m.start for m in markers)

    for match in _RU_NOT_PAST.finditer(text):
        markers.append(_Marker(match.start(), match.end(), False, "уже " + match["verb"]))
    for match in _RU_PAST.finditer(text):
        if free(match):
            verb = match["verb"] or match["verb2"] or match["verb3"]
            markers.append(_Marker(match.start(), match.end(), True, "ещё не " + verb))
    for match in _EN_NOT_PAST.finditer(text):
        markers.append(_Marker(match.start(), match.end(), False, "has already passed"))
    for match in _EN_PAST.finditer(text):
        if free(match):
            markers.append(_Marker(match.start(), match.end(), True, "has not passed yet"))
    return markers


def _distance(a: _Span, b: _Span) -> int:
    return max(a.start - b.end, b.start - a.end, 0)


def _sentences(text: str) -> list[_Span]:
    spans, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        spans.append(_Span(start, match.start()))
        start = match.end()
    spans.append(_Span(start, len(text)))
    return spans


def correct_date_status(answer: str, today: date, language: str) -> DateStatusResult:
    """Fix "passed / not passed" words so they match each nearby date and TODAY."""

    lang = "en" if language == "en" else "ru"
    dates = _dates(answer)
    if not dates:
        return DateStatusResult(answer, ())
    markers = _markers(answer)
    edits: list[tuple[int, int, str]] = []
    corrections: list[str] = []
    for sentence in _sentences(answer):
        in_dates = [d for d in dates if sentence.start <= d.start < sentence.end]
        if not in_dates:
            continue
        in_markers = [m for m in markers if sentence.start <= m.start < sentence.end]
        claimed: set[_Date] = set()
        for marker in in_markers:
            # Ties go to the earlier date: "до 15 декабря (уже прошёл)".
            nearest = min(in_dates, key=lambda d: (_distance(marker, d), d.start))
            claimed.add(nearest)
            is_past = nearest.value < today
            if marker.past != is_past:
                edits.append((marker.start, marker.end, marker.replacement))
                corrections.append(f"{nearest.value.isoformat()}: {'passed' if is_past else 'not passed'}")
        context = answer[sentence.start:sentence.end]
        if not _DEADLINE_CONTEXT[lang].search(context):
            continue
        for item in in_dates:
            if _START_BEFORE.search(answer[max(sentence.start, item.start - 8):item.start]):
                continue
            if item.value < today and item not in claimed:
                edits.append((item.end, item.end, _PAST_NOTE[lang]))
                corrections.append(f"{item.value.isoformat()}: passed note added")
    text = answer
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return DateStatusResult(text, tuple(corrections))
