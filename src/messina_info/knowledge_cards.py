"""Schema for knowledge cards distilled from source material."""

from dataclasses import dataclass
from datetime import date
from typing import Literal
from urllib.parse import urlsplit


KnowledgeCardStatus = Literal["official", "student_experience", "unverified"]


@dataclass(frozen=True)
class KnowledgeCard:
    id: str
    topic: str
    question: str
    answer: str
    status: KnowledgeCardStatus
    source_urls: tuple[str, ...]
    confirmations: int
    first_seen: date
    last_seen: date
    valid_for_academic_year: str | None
    language: str
    supporting_message_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.status not in ("official", "student_experience", "unverified"):
            raise ValueError("Unknown knowledge card status.")
        if self.status == "official" and not self.source_urls:
            raise ValueError("Official cards require at least one source URL.")
        for url in self.source_urls:
            try:
                parsed = urlsplit(url)
            except ValueError:
                raise ValueError("Source URLs must be absolute HTTP or HTTPS URLs.") from None
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("Source URLs must be absolute HTTP or HTTPS URLs.")
        if type(self.confirmations) is not int or self.confirmations < 0:
            raise ValueError("Confirmations must be a non-negative integer.")
        if self.first_seen > self.last_seen:
            raise ValueError("First seen must be on or before last seen.")
