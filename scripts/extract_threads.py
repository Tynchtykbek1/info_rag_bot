"""Extract informational Telegram questions and their substantial direct replies.

Usage: python scripts/extract_threads.py result.json 'scholarship|borsa' --out grants.jsonl

Output lives in the repository's ignored data directory. Question IDs are
random and regenerated on each run. Text may still contain personal details
that aren't identified by Telegram metadata.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

if __package__:
    from .analyze_group_questions import MENTION_RE, categorize, flatten_text, is_question
else:
    from analyze_group_questions import MENTION_RE, categorize, flatten_text, is_question


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
IDENTITY_FIELDS = ("from", "from_id", "actor", "actor_id", "forwarded_from")
MENTION_TYPES = {"mention", "mention_name", "text_mention"}
SENSITIVE_ENTITY_TYPES = MENTION_TYPES | {"link", "url", "email", "phone"}
URL_RE = re.compile(
    r"\b[a-z][a-z0-9+.-]*://[^\s<>]+|\bwww\.[^\s<>]+|"
    r"(?<![\w@.-])(?:[a-z0-9-]+\.)+[a-z]{2,}(?:[/?#][^\s<>]+)", re.I,
)
EMAIL_RE = re.compile(r"[\w.!#$%&'*+/=?^`{|}~-]+@(?:[\w-]+\.)+[a-z]{2,}(?![\w-])", re.I)
IBAN_RE = re.compile(
    r"\b[a-z]{2}[0-9]{2}(?:[a-z0-9]{11,30}|(?:[ \t\u00a0\u202f]+[a-z0-9]{4}){2,7}"
    r"[ \t\u00a0\u202f]+[a-z0-9]{2,4})(?!\w)", re.I,
)
# The letters in the numeric positions cover Italian omocodia substitutions.
CODICE_FISCALE_RE = re.compile(
    r"\b[a-z]{6}[0-9lmnpqrstuv]{2}[abcdehlmprst][0-9lmnpqrstuv]{2}"
    r"[a-z][0-9lmnpqrstuv]{3}[a-z]\b", re.I,
)
PHONE_RE = re.compile(
    r"(?<![\w+])"
    r"(?!(?:[12][0-9]{3}-[01][0-9]-[0-3][0-9]|[0-3]?[0-9][.-][01]?[0-9][.-][12][0-9]{3})(?!\w))"
    r"(?:\+|\()?[0-9](?:[ \t\u00a0\u202f.()\-]*[0-9]){6,14}\)?(?!\w)"
)
# Match the entire URL or email from whichever starts first, including when
# an email domain starts with www or a URL contains an email address.
URL_OR_EMAIL_RE = re.compile(rf"(?:{URL_RE.pattern})|(?:{EMAIL_RE.pattern})", re.I)
SENSITIVE_PATTERNS = (URL_OR_EMAIL_RE, IBAN_RE, CODICE_FISCALE_RE, PHONE_RE)


def author_pattern(messages: list[dict]) -> re.Pattern[str]:
    identities = set()
    for message in messages:
        for field in IDENTITY_FIELDS:
            value = message.get(field)
            if isinstance(value, (str, int)) and (value := str(value).strip()):
                identities.add(" ".join(value.split()))
                if field.endswith("_id"):
                    match = re.fullmatch(r"(?:user|channel|chat)?(-?\d+)", value)
                    if match:
                        identities.add(match[1])
    # Skip unrelated names before testing their full patterns on large exports.
    by_initial = defaultdict(list)
    for value in sorted(identities, key=len, reverse=True):
        by_initial[value[0].casefold()].append(value)
    alternatives = "|".join(
        "(?=[" + "".join(sorted({re.escape(value[0]) for value in values})) + "])(?:"
        + "|".join(map(re.escape, values)) + ")"
        for values in by_initial.values()
    )
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)" if alternatives else r"(?!)", re.I)


def anonymized_text(message: dict, authors: re.Pattern[str] | None = None) -> str:
    raw = message.get("text", "")
    text = flatten_text(raw)
    for pattern in SENSITIVE_PATTERNS:
        text = pattern.sub(" ", text)
    text = " ".join(text.split())
    entities = message.get("text_entities") or []
    if isinstance(raw, list):
        entities = [*entities, *raw]
    for entity in entities:
        if isinstance(entity, dict) and entity.get("type") in SENSITIVE_ENTITY_TYPES:
            value = entity.get("text")
            if isinstance(value, str) and value.strip():
                text = re.sub(re.escape(" ".join(value.split())), " ", text, flags=re.I)
    text = MENTION_RE.sub(" ", text)
    if authors is not None:
        text = authors.sub(" ", text)
    return " ".join(text.split())


def extract_threads(messages: list[dict], topic: re.Pattern[str]) -> Iterator[dict]:
    authors = author_pattern(messages)
    posts = [
        (message, anonymized_text(message, authors))
        for message in messages
        if message.get("type") == "message"
    ]
    replies = defaultdict(list)
    for message, text in posts:
        parent_id = message.get("reply_to_message_id")
        if parent_id is not None and len(text) >= 40:
            replies[parent_id].append({"date": (message.get("date") or "")[:10], "text": text})

    for message, text in posts:
        answers = replies.get(message.get("id"))
        if not answers or not topic.search(text) or not is_question(text, 1, len(text)):
            continue
        category, _ = categorize(text)
        if category == "info":
            yield {
                "qid": uuid4().hex,
                "date": (message.get("date") or "")[:10],
                "question": text,
                "replies": answers,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("topic", help="Case-insensitive regex matched against question text")
    parser.add_argument("--out", default="threads.jsonl", help="JSONL filename under data/")
    args = parser.parse_args()
    try:
        topic = re.compile(args.topic, re.I)
    except re.error:
        parser.error("invalid topic regex")

    filename = Path(args.out)
    if filename.name != args.out or filename.suffix.lower() != ".jsonl":
        parser.error("--out must be a .jsonl filename under data/")
    output = DATA_DIR / filename
    if output.resolve().parent != DATA_DIR or output.resolve() == args.export.resolve():
        parser.error("output must be inside data/ and separate from the input")

    try:
        export = json.loads(args.export.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError):
        parser.exit(1, "Could not read the Telegram JSON export.\n")
    if not isinstance(export, dict) or not isinstance(export.get("messages"), list):
        parser.exit(1, "Expected a Telegram chat export with a messages array.\n")

    temporary_path = None
    count = 0
    try:
        DATA_DIR.mkdir(exist_ok=True)
        with NamedTemporaryFile(
            mode="w", dir=DATA_DIR, suffix=".tmp", encoding="utf-8", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            for thread in extract_threads(export["messages"], topic):
                stream.write(json.dumps(thread, ensure_ascii=False) + "\n")
                count += 1
        temporary_path.replace(output)
    except OSError:
        parser.exit(1, "Could not write the private JSONL.\n")
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f"Extracted {count} threads.")


if __name__ == "__main__":
    main()
