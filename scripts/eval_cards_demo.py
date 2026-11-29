"""Evaluate draft-card retrieval using local E5 and print aggregate metrics only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from messina_info.cards_demo import (
    CARDS_PATH_ENV, CARDS_THRESHOLD_ENV, DEFAULT_CARDS_PATH, DEFAULT_MIN_SCORE,
    CardHit, CardIndex, load_cards, parse_min_score,
)
from messina_info.embeddings import DEFAULT_EMBEDDING_MODEL, EMBEDDING_MODEL_ENV, SentenceTransformerEmbeddingProvider


OUT_OF_SCOPE = (
    "Когда крайний срок подачи заявки на стипендию ERSU?",
    "До скольки работает университетская столовая по субботам?",
    "Где купить недорогие авиабилеты из Катании в Рим?",
    "Как найти квартиру в аренду рядом с кампусом?",
    "На каком автобусе доехать до пляжа в Торре-Фаро?",
    "Как зарегистрироваться на экзамен в личном кабинете университета?",
    "Есть ли в Мессине вечерние курсы итальянского для начинающих?",
    "Где можно распечатать дипломную работу рядом с университетом?",
    "Как записаться на приём к стоматологу в Мессине?",
    "Какой тариф мобильной связи лучше выбрать студенту?",
    "Можно ли одолжить учебник по математике в библиотеке?",
    "Во сколько отправляется последний паром в Реджо-ди-Калабрия?",
    "Когда начнутся занятия на первом курсе инженерного факультета?",
    "Где в Мессине купить подержанный велосипед?",
    "Какие документы нужны для продления абонемента в спортзал?",
)


def load_thread_questions(path: Path) -> dict[str, str]:
    questions = {}
    try:
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    row = None
                if not isinstance(row, dict) or any(
                    not isinstance(row.get(field), str) or not row[field].strip()
                    for field in ("qid", "question")
                ):
                    raise ValueError(f"{path}:{number}: expected a thread with qid and question")
                if row["qid"] in questions:
                    raise ValueError(f"{path}:{number}: duplicate qid")
                questions[row["qid"]] = row["question"]
    except (OSError, UnicodeError):
        raise ValueError(f"Cannot read threads JSONL: {path}") from None
    return questions


def hit_rate(cases: list[tuple[str, tuple[CardHit, ...]]], k: int, threshold: float = -1) -> str:
    if not cases:
        return "—"
    found = sum(any(hit.card.id == card_id and hit.score >= threshold for hit in hits[:k]) for card_id, hits in cases)
    return f"{found}/{len(cases)} ({found / len(cases):.1%})"


def refusal_rate(ranked: list[tuple[CardHit, ...]], threshold: float) -> str:
    refused = sum(hits[0].score < threshold for hits in ranked)
    return f"{refused}/{len(ranked)} ({refused / len(ranked):.1%})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=Path, default=os.getenv(CARDS_PATH_ENV) or DEFAULT_CARDS_PATH)
    parser.add_argument("--threads", type=Path, default=Path("data/threads_permesso.jsonl"))
    parser.add_argument("--model", default=os.getenv(EMBEDDING_MODEL_ENV) or DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--min-score", type=parse_min_score, default=os.getenv(CARDS_THRESHOLD_ENV) or DEFAULT_MIN_SCORE)
    parser.add_argument("--thresholds", type=parse_min_score, nargs="+", default=[0.75, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92])
    args = parser.parse_args()

    try:
        cards = load_cards(args.cards)
        questions = load_thread_questions(args.threads)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    support_pairs = [(card.id, qid) for card in cards for qid in dict.fromkeys(card.supporting_message_ids)]
    matched = [(card_id, qid) for card_id, qid in support_pairs if qid in questions]
    unique_qids = list(dict.fromkeys(qid for _, qid in matched))

    start = perf_counter()
    try:
        index = CardIndex(cards, SentenceTransformerEmbeddingProvider(args.model))
        ranked = index.search_many([*(questions[qid] for qid in unique_qids), *OUT_OF_SCOPE], k=3)
    except Exception as exc:
        elapsed_ms = (perf_counter() - start) * 1000
        parser.exit(1, f"Вызовы LLM: 0 · {elapsed_ms:.0f} мс · ошибки: 1 ({type(exc).__name__})\n")
    elapsed_ms = (perf_counter() - start) * 1000
    by_qid = dict(zip(unique_qids, ranked[:len(unique_qids)]))
    set_a = [(card_id, by_qid[qid]) for card_id, qid in matched]
    set_b = ranked[len(unique_qids):]
    print(f"A · in-sample (оптимистичная оценка): {len(set_a)} пар карточка–вопрос; пропущено ссылок: {len(support_pairs) - len(set_a)}")
    print(f"A без порога · top-1 {hit_rate(set_a, 1)} · top-3 {hit_rate(set_a, 3)}")
    print(f"B · вне темы · отказ при {args.min_score:g}: {refusal_rate(set_b, args.min_score)}")
    print("\nПорог | A top-1 | A top-3 | B отказ")
    print("--- | --- | --- | ---")
    for threshold in sorted({args.min_score, *args.thresholds}):
        print(f"{threshold:g} | {hit_rate(set_a, 1, threshold)} | {hit_rate(set_a, 3, threshold)} | {refusal_rate(set_b, threshold)}")
    print(f"E5: {len(ranked)} запросов · {elapsed_ms:.0f} мс, включая инициализацию · вызовы LLM: 0 · ошибки: 0")


if __name__ == "__main__":
    main()
