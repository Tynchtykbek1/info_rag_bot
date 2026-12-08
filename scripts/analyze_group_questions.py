"""Find frequently repeated questions in a Telegram group export (result.json).

Author names are never read into the report. Only question text, dates and
(optionally) short reply snippets are written.

Usage:
    python analyze_group_questions.py result.json --out report.md
    python analyze_group_questions.py result.json --encoder hash --out report.md   # no model download
    python analyze_group_questions.py result.json --threshold 0.92 --top 80 --with-replies
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

URL_RE = re.compile(r"https?://\S+|t\.me/\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")

# Question openers (RU / IT / EN). A message counts as a question if it has
# a "?" or begins with one of these words.
OPENERS = (
    "как", "где", "когда", "сколько", "почему", "зачем", "кто", "что", "какой",
    "какая", "какие", "какое", "можно ли", "нужно ли", "подскажите", "подскажи",
    "скажите", "есть ли", "кто-нибудь", "а если", "может кто",
    "come", "dove", "quando", "quanto", "quanti", "perché", "chi", "cosa",
    "qual", "quale", "quali", "posso", "devo", "c'è", "ci sono", "qualcuno",
    "how", "where", "when", "how much", "how many", "why", "who", "what",
    "which", "can i", "do i", "is there", "does anyone", "anyone know",
)
OPENER_RE = re.compile(r"^(?:%s)\b" % "|".join(re.escape(o) for o in OPENERS), re.I)


def flatten_text(raw) -> str:
    """Telegram stores text either as a string or as a list of fragments."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def clean(text: str) -> str:
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


GREET_RE = re.compile(
    r"\b(всем привет|привет всем|привет|здравствуйте|добрый (день|вечер)|ребят[аы]?|народ|друзья|"
    r"подскажите( пожалуйста)?|скажите( пожалуйста)?|кто[- ]?нибудь знает|кто знает|пожалуйста|плиз|плз|всем|"
    r"ciao|buongiorno|salve|hi|hello|guys)\b[,!.\s]*", re.I)
MATCH_RE = re.compile(
    r"напишите в лс|в лс\b|в личку|кто (из вас )?(летит|прилетает|едет)|есть кто|у кого[- ]?нибудь|"
    r"кто (сдаёт|сдает|ищет|может (скинуть|помочь|передать))|скинуть (евро|на)|обмен|ищу (сосед|комнат|попутчик)", re.I)
REALTIME_RE = re.compile(r"сегодня|завтра|сейчас|работает ли|до скольки|открыт", re.I)


def categorize(text: str) -> tuple[str, str]:
    """Return (category, core_text). Categories: info, matching, realtime, short."""
    if MATCH_RE.search(text):
        return "matching", text
    core = GREET_RE.sub(" ", text).strip(" ?!.,)(")
    if len(core) < 15:
        return "short", core
    if REALTIME_RE.search(text):
        return "realtime", core
    return "info", core


def is_question(text: str, min_len: int, max_len: int) -> bool:
    if not (min_len <= len(text) <= max_len):
        return False
    return "?" in text or bool(OPENER_RE.match(text.strip()))


def load_messages(path: Path, *, include_raw: bool = False):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    messages = data.get("messages", [])
    out = []
    for m in messages:
        if m.get("type") != "message":  # skip service records
            continue
        text = clean(flatten_text(m.get("text", "")))
        if not text:
            continue
        out.append({
            "id": m.get("id"),
            "date": m.get("date", "")[:10],
            "text": text,
            "reply_to": m.get("reply_to_message_id"),
            **({"raw": m} if include_raw else {}),
        })
    return out


def encode_hash(texts: list[str], dim: int = 512) -> np.ndarray:
    """Dependency-free char n-gram hashing encoder. Rough, but needs no download."""
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        t = " " + t.lower() + " "
        for n in (3, 4, 5):
            for j in range(len(t) - n + 1):
                h = int(hashlib.md5(t[j:j + n].encode("utf-8")).hexdigest()[:8], 16)
                vecs[i, h % dim] += 1.0
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def encode_e5(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(
        [f"query: {t}" for t in texts],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)


def greedy_cluster(vecs: np.ndarray, threshold: float) -> list[list[int]]:
    """Assign each question to the first cluster whose SEED (first member) is
    >= threshold similar. Comparing to a fixed seed prevents "snowball" clusters
    that drift towards generic phrases. Fast enough for tens of thousands of questions.
    """
    n, d = vecs.shape
    seeds = np.zeros((n, d), dtype=np.float32)
    members: list[list[int]] = []
    k = 0
    for i in range(n):
        v = vecs[i]
        if k:
            sims = seeds[:k] @ v
            best = int(np.argmax(sims))
            if sims[best] >= threshold:
                members[best].append(i)
                continue
        seeds[k] = v
        members.append([i])
        k += 1
    return members


def shorten(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("--out", type=Path, default=Path("question_report.md"))
    ap.add_argument("--encoder", choices=["e5", "hash"], default="e5")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--threshold", type=float, default=None,
                    help="cosine threshold; default 0.90 for e5, 0.55 for hash. Tune by reading the report.")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--min-len", type=int, default=12)
    ap.add_argument("--max-len", type=int, default=500)
    ap.add_argument("--with-replies", action="store_true",
                    help="add up to 2 short reply snippets per cluster (helps writing answer cards)")
    args = ap.parse_args()

    threshold = args.threshold if args.threshold is not None else (0.90 if args.encoder == "e5" else 0.55)

    messages = load_messages(args.export)
    by_id = {m["id"]: m for m in messages}
    replies = defaultdict(list)
    for m in messages:
        if m["reply_to"] in by_id:
            replies[m["reply_to"]].append(m)

    questions = [m for m in messages if is_question(m["text"], args.min_len, args.max_len)]
    if not questions:
        raise SystemExit("No questions found. Check that the file is a Telegram JSON export.")

    cats = Counter()
    info_questions = []
    for q in questions:
        cat, core = categorize(q["text"])
        cats[cat] += 1
        if cat == "info":
            q["core"] = core
            info_questions.append(q)
    all_questions = len(questions)
    questions = info_questions
    if not questions:
        raise SystemExit("No informational questions left after filtering.")

    texts = [q["core"] for q in questions]
    vecs = encode_hash(texts) if args.encoder == "hash" else encode_e5(texts, args.model)
    clusters = greedy_cluster(vecs, threshold)
    clusters.sort(key=len, reverse=True)

    total_q = len(questions)  # informational questions only
    repeated = sum(len(c) for c in clusters if len(c) >= 2)

    def coverage(n: int) -> float:
        return sum(len(c) for c in clusters[:n]) / total_q

    dates = sorted(m["date"] for m in messages if m["date"])
    lines = [
        "# Frequent questions report",
        "",
        f"- Messages: {len(messages)} ({dates[0]} … {dates[-1]})",
        f"- Questions detected: {all_questions} -> informational: {cats['info']} "
        f"({cats['info'] / all_questions:.0%}), looking for people/things: {cats['matching']}, "
        f"time-sensitive 'today/now': {cats['realtime']}, too short: {cats['short']}",
        "- Clustering below covers informational questions only.",
        f"- Clusters: {len(clusters)} (encoder={args.encoder}, threshold={threshold})",
        f"- Questions that belong to a cluster of 2+: {repeated} ({repeated / total_q:.0%})",
        f"- Coverage by top clusters: top 10 = {coverage(10):.0%}, top 30 = {coverage(30):.0%}, "
        f"top 50 = {coverage(50):.0%}, top 100 = {coverage(100):.0%}",
        "",
        "Cluster quality depends on the threshold: if different topics are merged, raise it; "
        "if the same question is split, lower it.",
        "",
    ]

    for rank, members in enumerate(clusters[: args.top], 1):
        qs = [questions[i] for i in members]
        answered = sum(1 for q in qs if replies.get(q["id"]))
        qdates = sorted(q["date"] for q in qs)
        lines.append(f"## {rank}. ×{len(qs)} · answered {answered}/{len(qs)} · {qdates[0]} … {qdates[-1]}")
        lines.append("")
        for q in qs[:3]:
            lines.append(f"- {shorten(q['text'], 160)}")
        if args.with_replies:
            snippets = []
            for q in qs:
                for r in replies.get(q["id"], []):
                    if len(r["text"]) >= 20:
                        snippets.append(r["text"])
                    if len(snippets) >= 2:
                        break
                if len(snippets) >= 2:
                    break
            for s in snippets:
                lines.append(f"  - ↳ {shorten(s, 200)}")
        lines.append("")

    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Questions: {total_q}, clusters: {len(clusters)}, repeated share: {repeated / total_q:.0%}")
    print(f"Top 30 coverage: {coverage(30):.0%}, top 100: {coverage(100):.0%}")
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
