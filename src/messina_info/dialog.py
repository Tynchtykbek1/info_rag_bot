"""Short-lived dialog memory for the cards bot: enough to read "а если нет?" and "дай ссылку".

Nothing is written to disk. The previous *user* question only widens the search and is shown to the
selector; answer text still comes from catalogue cards alone.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from .intent_retrieval import IntentHit

MEMORY_SECONDS = 600.0
# Opening words and pronouns that point back to something said before.
_FOLLOWUP = re.compile(
    r"^\W*(?:а|и|но|тогда|то есть|тоесть)\b"
    r"|\b(?:это|этот|эту|этого|там|туда|оттуда|он|она|они|оно|его|ее|её|их|такой|такую|такие)\b",
    re.IGNORECASE,
)
_LINK_WORD = re.compile(r"ссылк|линк|\blink\b|источник", re.IGNORECASE)
_LINK_REQUEST_WORDS = 6


@dataclass(frozen=True)
class Turn:
    question: str
    intent_ids: tuple[str, ...]
    at: float

    def fresh(self, now: float) -> bool:
        return now - self.at <= MEMORY_SECONDS


def is_link_request(text: str) -> bool:
    return bool(_LINK_WORD.search(text)) and len(text.split()) <= _LINK_REQUEST_WORDS


def looks_like_followup(text: str, alone_top_score: float, min_score: float) -> bool:
    """A message that points back, or that finds nothing convincing by itself."""
    return bool(_FOLLOWUP.search(text)) or alone_top_score < min_score


def merge_hits(preferred: Sequence[IntentHit], other: Sequence[IntentHit], limit: int) -> list[IntentHit]:
    """Alternate both rankings without repeats, so the selector sees candidates for either reading."""
    merged: dict[str, IntentHit] = {}
    for pair in zip_longest(preferred, other):
        for hit in pair:
            if hit is not None:
                merged.setdefault(hit.intent.intent_id, hit)
    return list(merged.values())[:limit]
