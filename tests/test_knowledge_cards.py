from dataclasses import replace
from datetime import date

import pytest

from messina_info.knowledge_cards import KnowledgeCard


@pytest.fixture
def card():
    return KnowledgeCard(
        id="scholarship-deadline",
        topic="scholarships",
        question="When do applications close?",
        answer="Check the application portal for the deadline.",
        status="unverified",
        source_urls=(),
        confirmations=0,
        first_seen=date(2026, 9, 1),
        last_seen=date(2026, 9, 10),
        valid_for_academic_year="2026/2027",
        language="en",
        supporting_message_ids=("example-message",),
    )


def test_official_card_accepts_an_absolute_source_url(card):
    official = replace(card, status="official", source_urls=("https://example.org/grants",))
    assert official.status == "official"


def test_nonofficial_statuses_allow_empty_sources(card):
    assert card.source_urls == ()
    assert replace(card, status="student_experience", confirmations=2).source_urls == ()


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"status": "official"}, "at least one source URL"),
        ({"source_urls": ("grants",)}, "absolute HTTP or HTTPS"),
        ({"status": "draft"}, "Unknown knowledge card status"),
        ({"confirmations": -1}, "non-negative integer"),
        ({"confirmations": True}, "non-negative integer"),
        ({"last_seen": date(2026, 8, 1)}, "First seen"),
    ],
)
def test_invalid_cards_are_rejected(card, changes, error):
    with pytest.raises(ValueError, match=error):
        replace(card, **changes)
