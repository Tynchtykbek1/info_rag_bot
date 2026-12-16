"""Rank intent examples with symmetric embeddings and BM25.

Two fusion methods:
- "rrf" (default, the original): reciprocal rank fusion of dense and BM25 example rankings.
  Scores are rank-based, so the top hit is always near 1.
- "sum" (v2): best example cosine per card plus a small weight of the card's BM25 score
  (normalized by the best card for the question), over chat-normalized, prefix-stemmed
  tokens. Scores stay in [0, 1] and carry absolute similarity. Chosen offline on the tune
  split of scripts/eval_card_retrieval.py (see scripts/retrieval_lab.py).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .cards_demo import cached_embeddings
from .embeddings import EmbeddingProvider, normalize_vectors
from .intents import DATA_DIR, Intent


RRF_K = 60
RETRIEVAL_METHODS = ("rrf", "sum")
DEFAULT_LEXICAL_WEIGHT = 0.1
STEM_LENGTH = 5
# Chat spellings mapped to one form, applied to questions and cards alike (method "sum").
CHAT_NORMALIZATION = {
    "внж": "пермессо", "permesso": "пермессо",
    "ричевуту": "ричевута", "ричевуты": "ричевута", "ричевуте": "ричевута", "ricevuta": "ричевута",
    "questura": "квестура", "изее": "isee", "исее": "isee", "ерсу": "ersu", "эрсу": "ersu",
    "каф": "caf", "кафе": "caf", "поста": "posta", "посте": "posta", "почта": "posta",
    "отпечатки": "отпечатк", "фингерпринт": "отпечатк", "impronte": "отпечатк",
    "оспиталита": "hospitality", "оспиталиту": "hospitality", "госпиталити": "hospitality",
    "хоспиталити": "hospitality", "ospitalita": "hospitality", "ospitalità": "hospitality",
    # Added 2026-12-16 from counts over 28k group questions (scripts/retrieval_lab.py notes):
    # frequent chat forms that stemming alone does not join with the card wording.
    **dict.fromkeys(("стипа", "стипу", "стипы", "стипуха", "стипуху", "стипухи", "степа", "степу", "степы",
                     "степуха", "степуху", "степухи", "степендия", "степендию", "степендии"), "стипендия"),
    **dict.fromkeys(("доки", "доков", "доку", "докам", "доками"), "документы"),
    **dict.fromkeys(("изе", "иззе", "исе", "iseeu", "iseeup"), "isee"),
    **dict.fromkeys(("фингер", "фингерпринта", "пальцев"), "отпечатк"),
    **dict.fromkeys(("хоспитали", "оспиталити", "хоспиталита", "оспиталиты"), "hospitality"),
    "эссе3": "esse3", "кафа": "caf", "пост": "posta", "kit": "кит",
}
TOP_EXAMPLE_BONUS = 0.1
TITLE_WEIGHT = 0.1
DEFAULT_INTENT_LIMIT = 5
_WORDS = re.compile(r"[^\W_]+")


def _tokens(text: str) -> list[str]:
    return _WORDS.findall(text.casefold().replace("ё", "е"))


def stemmed_tokens(text: str) -> list[str]:
    """Normalize chat spellings, then cut long words to a short prefix (crude Russian stemming)."""
    words = (CHAT_NORMALIZATION.get(word, word) for word in _tokens(text))
    return [word[:STEM_LENGTH] if len(word) > STEM_LENGTH and not word.isdigit() else word for word in words]


def query_prefix(model_name: str) -> str:
    """E5 (the default family) needs the symmetric "query: " prefix; BGE models take plain text."""
    return "" if "bge" in model_name.casefold() else "query: "


class BM25:
    def __init__(self, texts: Sequence[str], tokenizer=_tokens) -> None:
        self._tokenizer = tokenizer
        counts = [Counter(tokenizer(text)) for text in texts]
        mean_length = sum(sum(doc.values()) for doc in counts) / len(counts) or 1
        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        k1, b = 1.5, 0.75
        for index, doc in enumerate(counts):
            normalizer = k1 * (1 - b + b * sum(doc.values()) / mean_length)
            for token, count in doc.items():
                postings[token].append((index, count * (k1 + 1) / (count + normalizer)))
        self.postings = postings
        self.idf = {token: math.log1p((len(counts) - len(rows) + .5) / (len(rows) + .5))
                    for token, rows in postings.items()}

    def scores(self, question: str) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for token in dict.fromkeys(self._tokenizer(question)):
            for index, weight in self.postings.get(token, ()):
                scores[index] += self.idf[token] * weight
        return scores

    def rank(self, question: str) -> list[int]:
        scores = self.scores(question)
        return sorted(scores, key=lambda index: (-scores[index], index))


def reciprocal_rank_fusion(*rankings: Sequence[int], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1 / (k + rank)
    return dict(scores)


@dataclass(frozen=True)
class IntentHit:
    intent: Intent
    score: float


def aggregate_intents(
    intents: Sequence[Intent], owners: Sequence[int], scores: Mapping[int, float], *, k: int = DEFAULT_INTENT_LIMIT,
) -> tuple[IntentHit, ...]:
    by_intent: dict[int, list[float]] = defaultdict(list)
    for index, score in scores.items():
        by_intent[owners[index]].append(score)
    hits = []
    for owner, values in by_intent.items():
        top = sorted(values, reverse=True)[:3]
        hits.append(IntentHit(intents[owner], top[0] + TOP_EXAMPLE_BONUS * sum(top) / len(top)))
    return tuple(sorted(hits, key=lambda hit: (-hit.score, hit.intent.intent_id))[:k])


@dataclass(frozen=True)
class IntentRankings:
    rankings: dict[str, tuple[IntentHit, ...]]
    stage_seconds: dict[str, float]


class IntentIndex:
    def __init__(
        self, intents: Sequence[Intent], embedder: EmbeddingProvider, *,
        cache_dir: Path = DATA_DIR / "intent_embeddings", method: str = "rrf",
        lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
    ) -> None:
        if not intents:
            raise ValueError("Intent index requires at least one intent")
        if method not in RETRIEVAL_METHODS:
            raise ValueError(f"retrieval method must be one of {', '.join(RETRIEVAL_METHODS)}")
        if not 0 <= lexical_weight <= 1:
            raise ValueError("lexical weight must be between 0 and 1")
        self.intents = tuple(intents)
        self.method = method
        self._lexical_weight = lexical_weight
        self._embedder = embedder
        self._prefix = query_prefix(embedder.model_name)
        examples = [example for intent in self.intents for example in intent.examples]
        self._owners = np.array([i for i, intent in enumerate(self.intents) for _ in intent.examples])
        titles = [intent.title for intent in self.intents]
        namespace = "intents-e5-v1" if self._prefix else "intents-plain-v1"
        vectors = cached_embeddings(
            self._prepare(examples + titles), embedder, cache_dir, namespace=namespace,
        )
        self._examples, self._titles = vectors[:len(examples)], vectors[len(examples):]
        self._bm25 = BM25(examples)
        if method == "sum":
            # Titles are searchable documents too; each document belongs to one card.
            self._doc_owners = np.concatenate([self._owners, np.arange(len(self.intents))])
            self._stem_bm25 = BM25(examples + titles, tokenizer=stemmed_tokens)

    def _prepare(self, texts: Sequence[str]) -> list[str]:
        prepared = []
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"query text at position {index} must not be empty")
            prepared.append(self._prefix + text.strip())
        return prepared

    def _encode_question(self, question: str) -> np.ndarray:
        vector, = normalize_vectors(self._embedder.encode(self._prepare([question])), expected_rows=1)
        return vector

    def rank(
        self, question: str, *, include_baselines: bool = True, k: int = DEFAULT_INTENT_LIMIT,
    ) -> IntentRankings:
        if self.method == "sum":
            return self._rank_sum(question, k=k)
        start = perf_counter()
        vector = self._encode_question(question)
        cosine = (1 - TITLE_WEIGHT) * (self._examples @ vector)
        cosine += TITLE_WEIGHT * (self._titles @ vector)[self._owners]
        dense = np.argsort(-cosine, kind="stable").tolist()
        dense_end = perf_counter()
        bm25 = self._bm25.rank(question)
        bm25_end = perf_counter()

        rankings = {"hybrid": self._fused_intents(dense, bm25, k=k)}
        hybrid_end = perf_counter()
        timings = {
            "dense_rank": dense_end - start, "bm25_rank": bm25_end - dense_end,
            "hybrid_fusion": hybrid_end - bm25_end,
        }
        if include_baselines:
            for mode, ranking in (("dense", dense), ("bm25", bm25)):
                start = perf_counter()
                rankings[mode] = self._fused_intents(ranking, k=k)
                timings[f"{mode}_aggregation"] = perf_counter() - start
        return IntentRankings(rankings, timings)

    def max_cosine(self, question: str) -> dict[str, float]:
        """Best example cosine per intent: an absolute relevance signal.

        Hybrid scores are rank-based (the top hit is always near 1), so they
        cannot tell an off-topic question from a real match.
        """
        vector = self._encode_question(question)
        cosine = self._examples @ vector
        best: dict[str, float] = {}
        for owner, value in zip(self._owners.tolist(), cosine.tolist()):
            intent_id = self.intents[owner].intent_id
            best[intent_id] = max(best.get(intent_id, -1.0), value)
        return best

    def _fused_intents(self, *rankings: Sequence[int], k: int) -> tuple[IntentHit, ...]:
        maximum = len(rankings) * (1 + TOP_EXAMPLE_BONUS) / (RRF_K + 1)
        scores = {index: score / maximum for index, score in reciprocal_rank_fusion(*rankings).items()}
        return aggregate_intents(self.intents, self._owners, scores, k=k)

    def _rank_sum(self, question: str, *, k: int) -> IntentRankings:
        start = perf_counter()
        vector = self._encode_question(question)
        doc_cosine = np.concatenate([self._examples @ vector, self._titles @ vector])
        dense = np.full(len(self.intents), -1.0, dtype=np.float32)
        np.maximum.at(dense, self._doc_owners, doc_cosine)
        dense_end = perf_counter()
        lexical = np.zeros(len(self.intents), dtype=np.float32)
        for index, score in self._stem_bm25.scores(question).items():
            owner = self._doc_owners[index]
            lexical[owner] = max(lexical[owner], score)
        top = float(lexical.max())
        if top > 0:
            lexical /= top
        scores = (np.clip(dense, 0, 1) + self._lexical_weight * lexical) / (1 + self._lexical_weight)
        order = np.argsort(-scores, kind="stable")[:k]
        hits = tuple(IntentHit(self.intents[i], float(scores[i])) for i in order)
        end = perf_counter()
        return IntentRankings({"hybrid": hits}, {"dense_rank": dense_end - start, "sum_fusion": end - dense_end})
