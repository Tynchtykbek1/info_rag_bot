from pathlib import Path
from types import SimpleNamespace

import pytest

from messina_info.bot_settings import BotSettings, CardsBotSettings, create_chat_service, load_bot_settings
from messina_info.embeddings import DEFAULT_EMBEDDING_MODEL
from messina_info.llm import DEFAULT_GEMINI_MODEL
from messina_info.reranking import DEFAULT_ONNX_FILE, DEFAULT_RERANKER_MODEL


TOKEN = "123456:secret-token-value"


def test_cards_mode_loads_only_its_own_settings() -> None:
    settings = load_bot_settings({
        "TELEGRAM_BOT_TOKEN": TOKEN, "BOT_MODE": "cards",
        "MESSINA_CARDS_PATH": "data/draft.jsonl", "MESSINA_CARDS_MIN_SCORE": "0.9",
        "MESSINA_RERANKER_BACKEND": "unused",
    })
    assert isinstance(settings, CardsBotSettings)
    assert settings.cards_paths == (Path("data/draft.jsonl"),)
    assert settings.min_score == 0.9
    assert TOKEN not in repr(settings)


def test_cards_mode_sum_retrieval_uses_its_own_model_and_thresholds() -> None:
    base = {"TELEGRAM_BOT_TOKEN": TOKEN, "BOT_MODE": "cards", "MESSINA_EMBEDDING_MODEL": "intfloat/e5"}
    settings = load_bot_settings({**base, "MESSINA_INTENT_RETRIEVAL": "sum",
                                  "MESSINA_INTENT_EMBEDDING_MODEL": "BAAI/bge-m3"})
    assert (settings.retrieval_method, settings.embedding_model) == ("sum", "BAAI/bge-m3")
    assert (settings.min_score, settings.min_margin) == (.80, .08)
    legacy = load_bot_settings(base)
    assert (legacy.retrieval_method, legacy.embedding_model) == ("rrf", "intfloat/e5")
    assert (legacy.min_score, legacy.min_margin) == (.86, .06)
    explicit = load_bot_settings({**base, "MESSINA_INTENT_RETRIEVAL": "sum", "MESSINA_INTENT_MIN_SCORE": ".9"})
    assert explicit.min_score == .9
    with pytest.raises(ValueError, match="MESSINA_INTENT_RETRIEVAL"):
        load_bot_settings({**base, "MESSINA_INTENT_RETRIEVAL": "magic"})


def test_settings_defaults_and_secret_repr() -> None:
    settings = load_bot_settings({"TELEGRAM_BOT_TOKEN": TOKEN})

    assert settings.database_path == Path("messina.db")
    assert settings.index_path == Path(".retrieval-index")
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.gemini_model == DEFAULT_GEMINI_MODEL
    assert settings.gemini_timeout_seconds == 30.0
    assert settings.reranker_model == DEFAULT_RERANKER_MODEL
    assert settings.reranker_backend == "onnx"
    assert settings.reranker_provider == "CPUExecutionProvider"
    assert settings.reranker_file == DEFAULT_ONNX_FILE
    assert (settings.candidate_k, settings.reranker_batch_size) == (15, 8)
    assert TOKEN not in repr(settings)


def test_settings_overrides_are_parsed() -> None:
    settings = load_bot_settings({
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "MESSINA_DATABASE_PATH": "data/chat.db",
        "MESSINA_INDEX_PATH": "index",
        "MESSINA_EMBEDDING_MODEL": "embedding",
        "MESSINA_GEMINI_MODEL": "gemini",
        "MESSINA_GEMINI_TIMEOUT_SECONDS": "12.5",
        "MESSINA_RERANKER_MODEL": "reranker",
        "MESSINA_RERANKER_BACKEND": "torch",
        "MESSINA_RERANKER_PROVIDER": "Provider",
        "MESSINA_RERANKER_FILE": "",
        "MESSINA_CANDIDATE_K": "20",
        "MESSINA_RERANKER_BATCH_SIZE": "4",
    })
    assert settings.database_path == Path("data/chat.db")
    assert settings.index_path == Path("index")
    assert settings.gemini_timeout_seconds == 12.5
    assert settings.reranker_file is None
    assert (settings.candidate_k, settings.reranker_batch_size) == (20, 4)


def test_blank_optional_strings_use_defaults_from_env_template() -> None:
    settings = load_bot_settings({
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "MESSINA_GEMINI_MODEL": "",
        "MESSINA_DATABASE_PATH": " ",
    })
    assert settings.gemini_model == DEFAULT_GEMINI_MODEL
    assert settings.database_path == Path("messina.db")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MESSINA_CANDIDATE_K", "0"),
        ("MESSINA_CANDIDATE_K", "1.5"),
        ("MESSINA_RERANKER_BATCH_SIZE", "true"),
        ("MESSINA_GEMINI_TIMEOUT_SECONDS", "nan"),
        ("MESSINA_GEMINI_TIMEOUT_SECONDS", "-1"),
        ("MESSINA_RERANKER_BACKEND", "bad"),
    ],
)
def test_invalid_settings_are_rejected_without_token(name: str, value: str) -> None:
    with pytest.raises(ValueError) as exc:
        load_bot_settings({"TELEGRAM_BOT_TOKEN": TOKEN, name: value})
    assert TOKEN not in str(exc.value)


def test_missing_token_is_clear() -> None:
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        load_bot_settings({})


def test_service_factory_creates_each_dependency_once(monkeypatch, tmp_path: Path) -> None:
    calls = {name: [] for name in ("embedding", "index", "reranker", "llm", "rag", "chat", "experience")}

    def construct(name):
        def factory(*args, **kwargs):
            value = SimpleNamespace(name=name)
            calls[name].append((args, kwargs, value))
            return value
        return factory

    import messina_info.bot_settings as module
    monkeypatch.setattr(module, "SentenceTransformerEmbeddingProvider", construct("embedding"))
    monkeypatch.setattr(module, "load_retrieval_index", construct("index"))
    monkeypatch.setattr(module, "ONNXCrossEncoderReranker", construct("reranker"))
    monkeypatch.setattr(module, "GeminiProvider", construct("llm"))
    monkeypatch.setattr(module, "RAGService", construct("rag"))
    monkeypatch.setattr(module, "ChatService", construct("chat"))
    monkeypatch.setattr(module, "build_experience_retriever", construct("experience"))
    monkeypatch.setattr(module, "load_catalogues", lambda paths: ("cards", paths))
    settings = load_bot_settings({
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "MESSINA_DATABASE_PATH": str(tmp_path / "chat.db"),
        "MESSINA_EXPERIENCE_CARDS": str(tmp_path / "cards.jsonl"),
    })

    result = create_chat_service(settings)

    assert result is calls["chat"][0][2]
    assert all(len(items) == 1 for items in calls.values())
    assert calls["rag"][0][1]["candidate_k"] == 15
    assert calls["rag"][0][1]["reranker_batch_size"] == 8
    (cards, paths), embedding = calls["experience"][0][0]
    assert paths == (tmp_path / "cards.jsonl",) and embedding is calls["embedding"][0][2]
    assert calls["rag"][0][1]["experience_cards"] is calls["experience"][0][2]


def test_experience_cards_setting_defaults_disables_and_overrides(tmp_path: Path) -> None:
    import messina_info.bot_settings as module
    base = {"TELEGRAM_BOT_TOKEN": TOKEN}
    existing = tuple(path for path in module.DEFAULT_EXPERIENCE_CARDS if path.exists())
    assert load_bot_settings(base).experience_cards_paths == existing
    assert load_bot_settings({**base, "MESSINA_EXPERIENCE_CARDS": "none"}).experience_cards_paths == ()
    custom = load_bot_settings({**base, "MESSINA_EXPERIENCE_CARDS": str(tmp_path / "c.jsonl"),
                                "MESSINA_EXPERIENCE_MIN_SCORE": "0.7"})
    assert custom.experience_cards_paths == (tmp_path / "c.jsonl",)
    assert custom.experience_min_score == 0.7
    with pytest.raises(ValueError):
        load_bot_settings({**base, "MESSINA_EXPERIENCE_MIN_SCORE": "high"})


def test_disabled_experience_cards_build_no_retriever(monkeypatch) -> None:
    import messina_info.bot_settings as module
    built = []
    monkeypatch.setattr(module, "SentenceTransformerEmbeddingProvider", lambda model: object())
    monkeypatch.setattr(module, "load_retrieval_index", lambda *a, **k: object())
    monkeypatch.setattr(module, "ONNXCrossEncoderReranker", lambda *a, **k: object())
    monkeypatch.setattr(module, "build_experience_retriever", lambda *a, **k: built.append(a))
    rags = []
    monkeypatch.setattr(module, "RAGService", lambda *a, **k: rags.append(k) or object())
    monkeypatch.setattr(module, "ChatService", lambda *a, **k: object())
    create_chat_service(load_bot_settings({"TELEGRAM_BOT_TOKEN": TOKEN, "MESSINA_EXPERIENCE_CARDS": "none"}))
    assert built == [] and rags[0]["experience_cards"] is None


def test_service_factory_reports_index_failure_without_token(monkeypatch) -> None:
    import messina_info.bot_settings as module
    monkeypatch.setattr(module, "SentenceTransformerEmbeddingProvider", lambda model: object())
    monkeypatch.setattr(module, "load_retrieval_index", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    settings = load_bot_settings({"TELEGRAM_BOT_TOKEN": TOKEN})
    with pytest.raises(RuntimeError, match="Cannot load retrieval index") as exc:
        create_chat_service(settings)
    assert TOKEN not in str(exc.value)


def test_allowed_users_are_parsed_and_validated() -> None:
    base = {"TELEGRAM_BOT_TOKEN": TOKEN, "BOT_MODE": "cards"}
    assert load_bot_settings(base).allowed_users == frozenset()
    assert load_bot_settings({**base, "MESSINA_ALLOWED_USERS": "11, 22,"}).allowed_users == {11, 22}
    with pytest.raises(ValueError, match="numeric Telegram user ids"):
        load_bot_settings({**base, "MESSINA_ALLOWED_USERS": "@name"})
