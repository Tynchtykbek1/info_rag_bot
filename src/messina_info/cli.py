"""Command-line interface for building and evaluating retrieval indexes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Sequence

from .cards_demo import CARDS_PATH_ENV, CARDS_THRESHOLD_ENV
from .config import load_local_dotenv
from .embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_MODEL_ENV,
    SentenceTransformerEmbeddingProvider,
)
from .evaluation import evaluate_retrieval, load_retrieval_cases
from .intent_demo import (
    INTENT_EMBEDDING_MODEL_ENV, INTENTS_PATH_ENV, MIN_MARGIN_ENV, MIN_SCORE_ENV, RETRIEVAL_ENV,
    SELECTOR_CHOICES, SELECTOR_ENV, build_intent_demo, default_thresholds, parse_threshold,
)
from .intent_retrieval import RETRIEVAL_METHODS
from .intents import DEFAULT_INTENTS_PATH, split_intent_paths
from .retrieval import build_retrieval_index, load_retrieval_index
from .reranking import (
    DEFAULT_ONNX_FILE,
    DEFAULT_RERANKER_MODEL,
    ONNXCrossEncoderReranker,
    rerank_search,
)


def _provider(model: str) -> SentenceTransformerEmbeddingProvider:
    return SentenceTransformerEmbeddingProvider(model)


def _build(args: argparse.Namespace) -> int:
    index = build_retrieval_index(
        args.database, args.index, _provider(args.model), model_name=args.model
    )
    print(json.dumps(asdict(index.manifest), ensure_ascii=False, indent=2))
    return 0


def _search(args: argparse.Namespace) -> int:
    provider = _provider(args.model)
    index = load_retrieval_index(args.index, provider, expected_model=args.model)
    if args.mode == "fast":
        results = index.search(
            args.query,
            k=args.k,
            recency_weight=args.recency_weight,
            half_life_days=args.half_life_days,
        )
        output = [
            {
                "semantic_score": result.semantic_score,
                "recency_bonus": result.recency_bonus,
                "final_score": result.final_score,
                **asdict(result.document),
            }
            for result in results
        ]
    else:
        reranker = _reranker(args)
        reranked = rerank_search(
            index,
            args.query,
            reranker,
            k=args.k,
            candidate_k=args.candidate_k,
            batch_size=args.reranker_batch_size,
        )
        output = [
            {
                "dense_rank": result.dense_rank,
                "semantic_score": result.semantic_score,
                "reranker_score": result.reranker_score,
                "reranked_rank": result.reranked_rank,
                **asdict(result.document),
            }
            for result in reranked
        ]
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    provider = _provider(args.model)
    index = load_retrieval_index(args.index, provider, expected_model=args.model)
    cases = load_retrieval_cases(args.dataset)
    report = evaluate_retrieval(
        index,
        cases,
        min_score=args.min_score,
        reranker=_reranker(args) if args.mode == "quality" else None,
        candidate_k=args.candidate_k,
        reranker_batch_size=args.reranker_batch_size,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _ask(args: argparse.Namespace) -> int:
    from .llm import GeminiProvider
    from .rag import RAGService

    provider = _provider(args.model)
    index = load_retrieval_index(args.index, provider, expected_model=args.model)
    reranker = _reranker(args) if args.mode == "quality" else None
    service = RAGService(
        index,
        GeminiProvider(model=args.gemini_model, timeout_seconds=args.timeout),
        reranker=reranker,
        candidate_k=args.candidate_k,
        reranker_batch_size=args.reranker_batch_size,
    )
    result = service.answer(args.query, args.language, args.mode, args.k)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return 0 if result.status == "answered" else 2


def _cards_demo(args: argparse.Namespace) -> int:
    try:
        default_score, default_margin = default_thresholds(args.retrieval)
        min_score = default_score if args.min_score is None else args.min_score
        min_margin = default_margin if args.min_margin is None else args.min_margin
        service = build_intent_demo(args.intents, _provider(args.model), args.selector, min_score, min_margin,
                                    method=args.retrieval)
    except ValueError as exc:
        print(f"Ошибка запуска демо. {exc}", file=sys.stderr)
        return 1
    while True:
        try:
            question = input("Ваш вопрос (/exit для выхода) > ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if question == "/exit":
            return 0
        if not question:
            continue
        start = perf_counter()
        reply = service.reply(question)
        elapsed_ms = (perf_counter() - start) * 1000
        print(reply.text)
        candidates = ", ".join(f"{hit.intent.intent_id}={hit.score:.4f}" for hit in reply.hits)
        print(f"[debug] {reply.decision.kind} {','.join(reply.decision.intent_ids)} "
              f"latency_ms={elapsed_ms:.1f} candidates={candidates}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="messina-info")
    subparsers = parser.add_subparsers(dest="command", required=True)
    default_model = os.getenv(EMBEDDING_MODEL_ENV, DEFAULT_EMBEDDING_MODEL)

    build = subparsers.add_parser("build", help="build an exact vector index")
    build.add_argument("--database", type=Path, required=True)
    build.add_argument("--index", type=Path, required=True)
    build.add_argument("--model", default=default_model)
    build.set_defaults(handler=_build)

    search = subparsers.add_parser("search", help="search an existing index")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--model", default=default_model)
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--recency-weight", type=float, default=0.0)
    search.add_argument("--half-life-days", type=float, default=180.0)
    _add_reranker_arguments(search)
    search.set_defaults(handler=_search)

    evaluate = subparsers.add_parser("evaluate", help="evaluate retrieval cases")
    evaluate.add_argument("--index", type=Path, required=True)
    evaluate.add_argument("--dataset", type=Path, required=True)
    evaluate.add_argument("--model", default=default_model)
    evaluate.add_argument("--min-score", type=float)
    _add_reranker_arguments(evaluate)
    evaluate.set_defaults(handler=_evaluate)

    ask = subparsers.add_parser("ask", help="answer from grounded Telegram context")
    ask.add_argument("--index", type=Path, required=True)
    ask.add_argument("--query", required=True)
    ask.add_argument("--language", choices=("ru", "en", "it"), required=True)
    ask.add_argument("--model", default=default_model, help="embedding model")
    ask.add_argument("--gemini-model", default=os.getenv("MESSINA_GEMINI_MODEL", "gemini-2.5-flash"))
    ask.add_argument("--timeout", type=float, default=30.0)
    ask.add_argument("-k", type=int, default=5)
    _add_reranker_arguments(ask)
    ask.set_defaults(handler=_ask)

    cards = subparsers.add_parser("cards-demo", help="интерактивное демо черновых карточек")
    cards.add_argument("--intents", "--cards", type=Path, nargs="+", help="один или несколько каталогов JSONL",
                       default=split_intent_paths(
                           os.getenv(INTENTS_PATH_ENV) or os.getenv(CARDS_PATH_ENV) or DEFAULT_INTENTS_PATH))
    cards.add_argument("--min-score", type=parse_threshold,
                       default=os.getenv(MIN_SCORE_ENV) or os.getenv(CARDS_THRESHOLD_ENV) or None,
                       help="по умолчанию зависит от --retrieval")
    cards.add_argument("--min-margin", type=parse_threshold, default=os.getenv(MIN_MARGIN_ENV) or None)
    cards.add_argument("--model", default=os.getenv(INTENT_EMBEDDING_MODEL_ENV) or default_model)
    cards.add_argument("--retrieval", choices=RETRIEVAL_METHODS, default=os.getenv(RETRIEVAL_ENV) or "rrf",
                       help="rrf (прежний поиск) или sum (v2: сумма косинуса и BM25 со стеммингом)")
    selector = cards.add_mutually_exclusive_group()
    selector.add_argument("--selector", choices=SELECTOR_CHOICES, default=os.getenv(SELECTOR_ENV) or "top1")
    selector.add_argument("--no-llm", action="store_const", const="top1", dest="selector", help="обработка без LLM")
    cards.set_defaults(handler=_cards_demo)
    return parser


def _add_reranker_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=("fast", "quality"), default="fast")
    parser.add_argument("--candidate-k", type=int, default=15)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--reranker-backend", choices=("onnx", "torch"), default="onnx")
    parser.add_argument("--reranker-provider", default="CPUExecutionProvider")
    parser.add_argument("--reranker-file", default=DEFAULT_ONNX_FILE)
    parser.add_argument("--reranker-batch-size", type=int, default=8)


def _reranker(args: argparse.Namespace) -> ONNXCrossEncoderReranker:
    return ONNXCrossEncoderReranker(
        args.reranker_model,
        backend=args.reranker_backend,
        provider=args.reranker_provider,
        file_name=args.reranker_file,
    )


def main(argv: Sequence[str] | None = None) -> int:
    load_local_dotenv()
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
