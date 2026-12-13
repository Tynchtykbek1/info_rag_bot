import re

import pytest

from scripts.extract_threads import anonymized_text, author_pattern, extract_threads


def post(post_id, text, **fields):
    return {"id": post_id, "type": "message", "date": "2026-09-03T10:15:00", "text": text, **fields}


def test_extraction_filters_threads_and_redacts_exported_identities():
    question = "Where is the scholarship application portal?"
    answer = "Open the portal and choose the new grants form"
    messages = [
        post(1, question, **{"from": "Example Student", "from_id": "user456789"}),
        post(
            2,
            [
                "Example Student: ",
                answer,
                {"type": "mention_name", "text": "Another Student"},
                " @example https://t.me/example user456789 456789",
            ],
            reply_to_message_id=1,
        ),
        post(3, "Thanks!", reply_to_message_id=1),
        post(4, "Is the scholarship office open сегодня?", reply_to_message_id=None),
        post(5, answer, reply_to_message_id=4),
        post(6, "The scholarship portal is available.", reply_to_message_id=None),
        post(7, answer, reply_to_message_id=6),
        post(8, "Where can I find the enrollment form?"),
        post(9, answer, reply_to_message_id=8),
    ]
    thread, = extract_threads(messages, re.compile("scholarship", re.I))
    assert re.fullmatch("[0-9a-f]{32}", thread.pop("qid"))
    assert thread == {
        "date": "2026-09-03",
        "question": question,
        "replies": [{"date": "2026-09-03", "text": f": {answer}"}],
    }


def test_reply_threshold_uses_anonymized_text_and_includes_exactly_40_characters():
    messages = [
        post(1, "Where is the scholarship portal?"),
        post(2, "a" * 39 + " https://example.org", reply_to_message_id=1),
    ]
    topic = re.compile("scholarship")
    assert list(extract_threads(messages, topic)) == []
    messages.append(post(3, "a" * 40, reply_to_message_id=1))
    thread, = extract_threads(messages, topic)
    assert thread["replies"] == [{"date": "2026-09-03", "text": "a" * 40}]


@pytest.mark.parametrize(
    "sensitive",
    [
        "+39 (333) 123-4567",
        "0039 333 123 4567",
        "+39 (0)90 123 4567",
        "(090) 123 4567",
        "3331234567",
        "090.123.4567",
        "first.last+tag@example.org",
        "@synthetic_handle",
        "IT60X0542811101000000123456",
        "it60 x054 2811 1010 0000 0123 456",
        "DE89 3704 0044 0532 0130 00",
        "RSSMRA85T10A562S",
        "rssmraurtmlarsnx",
        "HTTPS://example.org/profile/person-token?auth=unique-secret#private",
        "example.org/profile/person-token",
        "t.me/+exampleInviteCode",
        "tg://user?id=456789",
    ],
)
def test_anonymized_text_removes_sensitive_patterns(sensitive):
    message = post(1, f"Prima {sensitive} dopo")
    assert anonymized_text(message, author_pattern([message])) == "Prima dopo"


def test_redaction_applies_to_questions_and_replies_with_telegram_entities():
    question = "Where is the permesso renewal portal?"
    answer = "Use the renewal form provided by the immigration office"
    messages = [
        post(1, f"{question} first.last+tag@example.org"),
        post(
            2,
            [
                answer + " ",
                {"type": "text_link", "text": "online", "href": "https://example.org/?token=secret"},
                " +39 333 123 4567 @synthetic_handle",
            ],
            reply_to_message_id=1,
        ),
    ]
    thread, = extract_threads(messages, re.compile("permesso"))
    assert thread["question"] == question
    assert thread["replies"] == [{"date": "2026-09-03", "text": f"{answer} online"}]


def test_redaction_preserves_ordinary_dates_in_text():
    text = "Is the permit appointment on 03.09.2026 or 2026-09-04?"
    assert anonymized_text(post(1, text), re.compile(r"(?!)")) == text
