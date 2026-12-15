"""Card retrieval experiments: compare encoders, lexical variants, fusion and reranking offline.

Uses the cases and metrics of scripts/eval_card_retrieval.py. No LLM, no network beyond
models already in the local Hugging Face cache. Only counts and ids are printed.

Every configuration is chosen on the "tune" split; "check" is printed for confirmation only.

Usage (CMD, .venv active):
    python scripts\\retrieval_lab.py --encoders e5-small e5-base --lexical stem
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts import eval_card_retrieval as ecr  # noqa: E402

CACHE = ROOT / ".eval-results" / "lab-embeddings"

ENCODERS = {
    # name: (model id, query prefix, document prefix)
    "e5-small": ("intfloat/multilingual-e5-small", "query: ", "query: "),
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "query: "),
    "e5-large": ("intfloat/multilingual-e5-large", "query: ", "query: "),
    "bge-m3": ("BAAI/bge-m3", "", ""),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
}

_WORDS = re.compile(r"[^\W_]+")

# Common chat spellings mapped to the words the cards use. Applied to questions and cards alike.
NORMALIZE = {
    "внж": "пермессо", "пермессо": "пермессо", "permesso": "пермессо", "вnж": "пермессо",
    "ричевута": "ричевута", "ricevuta": "ричевута", "ричевуту": "ричевута", "ричевуты": "ричевута",
    "ричевуте": "ричевута", "квестура": "квестура", "questura": "квестура",
    "изее": "isee", "исее": "isee", "иcee": "isee", "ерсу": "ersu", "эрсу": "ersu",
    "каф": "caf", "кафе": "caf", "почта": "posta", "поста": "posta", "посте": "posta",
    "отпечатки": "отпечатк", "фингерпринт": "отпечатк", "impronte": "отпечатк",
    "оспиталита": "hospitality", "оспиталиту": "hospitality", "госпиталити": "hospitality",
    "хоспиталити": "hospitality", "ospitalita": "hospitality", "ospitalità": "hospitality",
}


def tokens(text: str, mode: str) -> list[str]:
    words = _WORDS.findall(text.casefold().replace("ё", "е"))
    if mode in ("norm", "norm+stem"):
        words = [NORMALIZE.get(w, w) for w in words]
    if mode in ("stem", "norm+stem"):
        words = [w[:5] if len(w) > 5 and not w.isdigit() else w for w in words]
    if mode == "char":
        grams = []
        for w in words:
            padded = f" {w} "
            grams += [padded[i:i + 4] for i in range(max(1, len(padded) - 3))]
        return grams
    return words


class BM25:
    def __init__(self, docs: Sequence[list[str]], k1: float = 1.5, b: float = .75) -> None:
        counts = [Counter(doc) for doc in docs]
        mean = sum(len(d) for d in docs) / max(len(docs), 1) or 1
        self.n = len(docs)
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, doc in enumerate(counts):
            norm = k1 * (1 - b + b * sum(doc.values()) / mean)
            for tok, c in doc.items():
                self.postings[tok].append((i, c * (k1 + 1) / (c + norm)))
        self.idf = {t: math.log1p((self.n - len(r) + .5) / (len(r) + .5)) for t, r in self.postings.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for tok in dict.fromkeys(query):
            for i, w in self.postings.get(tok, ()):
                out[i] += self.idf[tok] * w
        return out


def encode(model_key: str, texts: list[str], prefix: str) -> np.ndarray:
    model_id = ENCODERS[model_key][0]
    key = hashlib.sha256(json.dumps([model_id, prefix, texts], ensure_ascii=False).encode()).hexdigest()
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    model = _MODELS.get(model_id) or SentenceTransformer(model_id, device="cpu")
    _MODELS[model_id] = model
    vectors = model.encode([prefix + t for t in texts], batch_size=16, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


_MODELS: dict[str, object] = {}


@dataclass
class Catalogue:
    ids: list[str]
    titles: list[str]
    answers: list[str]
    doc_texts: list[str]  # examples + titles
    doc_owner: np.ndarray

    @classmethod
    def build(cls, intents, extra_examples: dict[str, list[str]] | None = None) -> "Catalogue":
        ids, titles, answers, texts, owners = [], [], [], [], []
        for i, intent in enumerate(intents):
            ids.append(intent.intent_id)
            titles.append(intent.title)
            answers.append(intent.answer or "")
            for text in (*intent.examples, intent.title, *(extra_examples or {}).get(intent.intent_id, [])):
                texts.append(text)
                owners.append(i)
        return cls(ids, titles, answers, texts, np.array(owners))

    def per_card_max(self, doc_scores: np.ndarray) -> np.ndarray:
        out = np.full(len(self.ids), -1e9, dtype=np.float32)
        np.maximum.at(out, self.doc_owner, doc_scores)
        return out


def dense_card_scores(cat: Catalogue, questions: list[str], model_key: str) -> np.ndarray:
    _, qp, dp = ENCODERS[model_key]
    q = encode(model_key, questions, qp)
    d = encode(model_key, cat.doc_texts, dp)
    sims = q @ d.T
    return np.stack([cat.per_card_max(row) for row in sims])


def lexical_card_scores(cat: Catalogue, questions: list[str], mode: str) -> np.ndarray:
    bm = BM25([tokens(t, mode) for t in cat.doc_texts])
    return np.stack([cat.per_card_max(bm.scores(tokens(q, mode))) for q in questions])


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    """Per question, scale to [0, 1] by the top score (0 stays 0)."""
    top = scores.max(axis=1, keepdims=True)
    return np.where(top > 0, scores / np.where(top > 0, top, 1), 0)


def rrf(*matrices: np.ndarray, k: int = 60) -> np.ndarray:
    out = np.zeros_like(matrices[0])
    for m in matrices:
        order = np.argsort(-m, axis=1, kind="stable")
        ranks = np.empty_like(order)
        rows = np.arange(m.shape[0])[:, None]
        ranks[rows, order] = np.arange(1, m.shape[1] + 1)
        out += 1 / (k + ranks)
    return out


def rows_from(cat: Catalogue, cases: Sequence[ecr.Case], scores: np.ndarray,
              confidence: np.ndarray | None = None, top: int = 8) -> dict[str, list[ecr.Row]]:
    by_split: dict[str, list[ecr.Row]] = defaultdict(list)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :top]
    for i, case in enumerate(cases):
        ranked = [cat.ids[j] for j in order[i]]
        conf = float(confidence[i] if confidence is not None else scores[i, order[i, 0]])
        by_split[case.split].append(ecr.Row(case.gold, ranked, conf))
    return dict(by_split)


def rerank(cat: Catalogue, cases: Sequence[ecr.Case], base: np.ndarray, model_id: str, top: int,
           field: str) -> np.ndarray:
    """Cross-encoder scores for the top cards of the base ranking; others keep -inf."""
    from sentence_transformers import CrossEncoder

    key = hashlib.sha256(json.dumps([model_id, top, field, [c.question for c in cases],
                                     base.argsort(axis=1)[:, ::-1][:, :top].tolist(), cat.ids],
                                    ensure_ascii=False).encode()).hexdigest()
    path = CACHE / f"rerank-{key}.npy"
    if path.exists():
        return np.load(path)
    model = CrossEncoder(model_id, device="cpu", max_length=384)
    texts = {
        "title": cat.titles,
        "title+answer": [f"{t}. {a[:400]}" for t, a in zip(cat.titles, cat.answers)],
    }[field]
    out = np.full(base.shape, -1e9, dtype=np.float32)
    order = np.argsort(-base, axis=1, kind="stable")[:, :top]
    pairs = [(case.question, texts[j]) for i, case in enumerate(cases) for j in order[i]]
    scores = np.asarray(model.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float32)
    scores = scores.reshape(len(cases), top)
    rows = np.arange(len(cases))[:, None]
    out[rows, order] = scores
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def summarize(name: str, by_split: dict[str, list[ecr.Row]], max_wrong: float) -> dict[str, object]:
    return ecr.report(name, by_split, max_wrong)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalogues", type=Path, nargs="+", default=list(ecr.DEFAULT_CATALOGUES))
    parser.add_argument("--encoders", nargs="+", default=["e5-small"])
    parser.add_argument("--lexical", nargs="+", default=["raw", "stem", "norm+stem", "char"])
    parser.add_argument("--weights", nargs="+", type=float, default=[.0, .2, .35, .5])
    parser.add_argument("--rerankers", nargs="*", default=[])
    parser.add_argument("--rerank-top", type=int, default=10)
    parser.add_argument("--rerank-fields", nargs="+", default=["title", "title+answer"])
    parser.add_argument("--rerank-base-weight", type=float, default=.05)
    parser.add_argument("--max-wrong-share", type=float, default=.05)
    parser.add_argument("--augment-from-tune", action="store_true",
                        help="add answerable tune questions as examples of their gold card; "
                             "then only check/build are meaningful")
    parser.add_argument("--out", type=Path, default=ROOT / ".eval-results" / "retrieval-lab.json")
    args = parser.parse_args(argv)

    from messina_info.intents import load_catalogues

    cases = ecr.load_cases()
    extra: dict[str, list[str]] = defaultdict(list)
    if args.augment_from_tune:
        for case in cases:
            if case.split == "tune" and case.answerable:
                for intent_id in case.gold:
                    extra[intent_id].append(case.question)
        # Gate threshold is then chosen on step2_test and confirmed on step2_test2.
        cases = [dataclasses.replace(case, split="tune" if case.source == "step2_test" else case.split)
                 for case in cases if case.split != "tune"]
    cat = Catalogue.build(load_catalogues(args.catalogues), extra)
    questions = [c.question for c in cases]
    results = []

    lexical = {mode: lexical_card_scores(cat, questions, mode) for mode in args.lexical}
    for mode, scores in lexical.items():
        results.append(summarize(f"bm25:{mode}", rows_from(cat, cases, scores), args.max_wrong_share))

    for enc in args.encoders:
        dense = dense_card_scores(cat, questions, enc)
        results.append(summarize(f"dense:{enc}", rows_from(cat, cases, dense), args.max_wrong_share))
        for mode, lex in lexical.items():
            results.append(summarize(f"rrf:{enc}+{mode}", rows_from(cat, cases, rrf(dense, lex), dense.max(axis=1)),
                                     args.max_wrong_share))
            for w in args.weights:
                if w == 0:
                    continue
                fused = dense + w * rank_normalize(lex)
                results.append(summarize(f"sum:{enc}+{mode}@{w}", rows_from(cat, cases, fused),
                                         args.max_wrong_share))
        if args.rerankers:
            mode = next(iter(lexical))
            base = dense + args.rerank_base_weight * rank_normalize(lexical[mode])
            base_name = f"sum:{enc}+{mode}@{args.rerank_base_weight}"
            for model_id in args.rerankers:
                for field in args.rerank_fields:
                    scores = rerank(cat, cases, base, model_id, args.rerank_top, field)
                    name = f"rerank:{model_id.split('/')[-1]}:{field} over {base_name}"
                    results.append(summarize(name, rows_from(cat, cases, scores), args.max_wrong_share))
                    # Blend: keep the base order information, add the cross-encoder as a feature.
                    z = np.where(scores > -1e8, 1 / (1 + np.exp(-scores)), 0)
                    blend = np.where(scores > -1e8, base + .5 * z, -1e9)
                    results.append(summarize(name.replace("rerank:", "blend:"), rows_from(cat, cases, blend),
                                             args.max_wrong_share))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    sort_split = "check" if args.augment_from_tune else "tune"
    results.sort(key=lambda r: -(r[sort_split]["recall@1"]))
    ecr.print_table(results)


if __name__ == "__main__":
    main()
