import re

from scripts.extract_threads import extract_threads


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
