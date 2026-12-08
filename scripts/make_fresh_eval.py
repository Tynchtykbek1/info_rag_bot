"""Build the private fresh evaluation CSV from the Telegram export.

Run explicitly with --live-llm. Each uncached question can incur one billed
Gemini selection plus up to two transient-error retries. At the default .2 RPS,
80 uncached selections take at least 395 seconds of request spacing, plus local
embedding, the last request's latency, and any retry delays. Cache hits skip
Gemini. Group counts go to stdout and provider metrics go to stderr.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np

from messina_info.config import gemini_model, load_local_dotenv
from messina_info.embeddings import (
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    normalize_vectors,
    prepare_e5_queries,
)
from messina_info.intent_demo import (
    DEFAULT_INTENT_GEMINI_MODEL,
    IntentSelectionError,
    LLMSelector,
    ProviderTiming,
    normalize_question,
)
from messina_info.intent_retrieval import IntentIndex
from messina_info.intents import DATA_DIR, DEFAULT_INTENTS_PATH, Intent, load_intents

if __package__:
    from .analyze_group_questions import categorize, flatten_text, is_question, load_messages
    from .eval_intents import _load_csv, _load_jsonl, _write_csv
    from .extract_threads import anonymized_text
else:
    from analyze_group_questions import categorize, flatten_text, is_question, load_messages
    from eval_intents import _load_csv, _load_jsonl, _write_csv
    from extract_threads import anonymized_text


PERMIT_WORDS = ("permesso", "пермесс", "внж", "ричевут", "отпечат", "квестур", "кит", "почт")
GROUPS = ("permit", "other")
PER_GROUP = 40
DUPLICATE_COSINE = 0.95
EMBEDDING_BATCH = 64
COLUMNS = ["n", "group", "question", "decision", "intent_ids", "intent_title", "answer_status"]


class InsufficientQuestions(ValueError):
    """A group cannot fill its quota after screening."""


def load_exclusions(data_dir: Path, intents: Sequence[Intent]) -> list[str]:
    questions = [example for intent in intents for example in intent.examples]
    for filename in ("intents_dev_test.jsonl", "threads_permesso.jsonl"):
        questions.extend(row["question"] for row in _load_jsonl(data_dir / filename, "question"))
    for row in _load_csv(data_dir / "cards_heldout_labeled.csv", {"question"}):
        question = row["question"]
        if not question or not question.strip():
            raise ValueError("Missing question in held-out CSV")
        questions.append(question)
    return questions


def sample_questions(
    export: Path, exclusions: Sequence[str], embedder: EmbeddingProvider,
) -> list[tuple[str, str]]:
    exact = {normalize_question(question) for question in exclusions}
    reference_texts = dict.fromkeys(
        normalize_question(anonymized_text({"text": question})) for question in exclusions
    )
    reference_texts.pop("", None)
    exact.update(reference_texts)
    pools: dict[str, list[str]] = {group: [] for group in GROUPS}
    seen: set[str] = set()
    for message in load_messages(export, include_raw=True):
        if message["date"] < "2026-01-01":
            continue
        raw = message["raw"]
        original = normalize_question(flatten_text(raw.get("text", "")))
        if original in exact:
            continue
        question = anonymized_text(raw)
        if not is_question(question, 20, 300) or categorize(question)[0] != "info":
            continue
        normalized = normalize_question(question)
        if normalized in exact or normalized in seen:
            continue
        seen.add(normalized)
        group = "permit" if any(word in normalized for word in PERMIT_WORDS) else "other"
        pools[group].append(question)

    def encode(questions: Sequence[str]) -> np.ndarray:
        return normalize_vectors(embedder.encode(prepare_e5_queries(questions)), expected_rows=len(questions))

    references = encode(list(reference_texts)) if reference_texts else None
    randomizer = random.Random(2026)
    sample = []
    for group in GROUPS:
        pool = pools[group]
        # The first eligible questions in a random permutation form a uniform sample.
        randomizer.shuffle(pool)
        selected = []
        for start in range(0, len(pool), EMBEDDING_BATCH):
            batch = pool[start:start + EMBEDDING_BATCH]
            if references is not None:
                similarities = encode([normalize_question(question) for question in batch]) @ references.T
                batch = [question for question, scores in zip(batch, similarities)
                         if not np.any(scores > DUPLICATE_COSINE)]
            selected.extend(batch[:PER_GROUP - len(selected)])
            if len(selected) == PER_GROUP:
                break
        if len(selected) != PER_GROUP:
            raise InsufficientQuestions(f"{group} eligible={len(selected)} required={PER_GROUP}")
        sample.extend((group, question) for question in selected)
    return sample


def evaluate(
    sample: Sequence[tuple[str, str]], index: IntentIndex, selector: LLMSelector, output: Path,
) -> tuple[Counter[tuple[str, str]], list[ProviderTiming]]:
    rows = []
    counts: Counter[tuple[str, str]] = Counter()
    attempts: list[ProviderTiming] = []
    intents = {intent.intent_id: intent for intent in index.intents}
    for number, (group, question) in enumerate(sample, 1):
        hits = index.rank(question, include_baselines=False, k=selector.candidate_limit).rankings["hybrid"]
        try:
            decision = selector.select_strict(question, hits, on_attempt=attempts.append)
        except IntentSelectionError:
            kind, intent_ids = "error", ()
        else:
            kind, intent_ids = decision.kind, decision.intent_ids
        counts[group, kind] += 1
        selected = [intents[intent_id] for intent_id in intent_ids]
        rows.append([
            str(number), group, question, kind, "|".join(intent_ids),
            "|".join(intent.title for intent in selected), "|".join(intent.status for intent in selected),
        ])
    _write_csv(output, COLUMNS, rows)
    return counts, attempts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-llm", action="store_true", required=True, help="allow Gemini calls on cache misses")
    parser.add_argument("--max-rps", type=float, default=.2, help="maximum live requests per second (default: %(default)s)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_rps) or args.max_rps <= 0:
        parser.error("--max-rps must be positive and finite")

    load_local_dotenv()
    start = perf_counter()
    try:
        intents = load_intents(DEFAULT_INTENTS_PATH)
        exclusions = load_exclusions(DATA_DIR, intents)
        embedder = SentenceTransformerEmbeddingProvider()
        sample = sample_questions(DATA_DIR / "group_result.json", exclusions, embedder)
        index = IntentIndex(intents, embedder)

        from messina_info.llm import GeminiProvider

        selector = LLMSelector(
            GeminiProvider(model=gemini_model(DEFAULT_INTENT_GEMINI_MODEL), max_retries=0), max_rps=args.max_rps,
        )
        counts, attempts = evaluate(sample, index, selector, DATA_DIR / "fresh_eval.csv")
    except InsufficientQuestions as exc:
        parser.exit(1, f"Insufficient fresh questions ({exc}).\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Fresh evaluation failed ({type(exc).__name__}).\n")

    for group in GROUPS:
        print(f"{group} answered={counts[group, 'answer']} refused={counts[group, 'none']} "
              f"clarify={counts[group, 'clarify']} multi={counts[group, 'multi']}")
    call_ms = sum(attempt.call_seconds for attempt in attempts) * 1000
    wait_ms = sum(attempt.wait_seconds for attempt in attempts) * 1000
    print(f"LLM provider_calls={selector.provider_calls} failed_selections={selector.provider_errors} "
          f"cache_hits={selector.cache_hits} cache_errors={selector.cache_errors} "
          f"provider_latency_ms={call_ms:.0f} rate_limit_wait_ms={wait_ms:.0f} "
          f"elapsed_ms={(perf_counter() - start) * 1000:.0f}", file=sys.stderr)
    if selector.error_counts:
        print("LLM attempt errors " + " ".join(f"{kind}={count}" for kind, count in sorted(selector.error_counts.items())),
              file=sys.stderr)
    return int(selector.provider_errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
