import json
import os
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from messina_info.intent_demo import (
    Decision, IntentDemo, IntentSelectionError, LLMSelector, TopOneSelector, validate_decision,
)
from messina_info.intent_retrieval import IntentHit, IntentIndex, aggregate_intents, reciprocal_rank_fusion
from messina_info.intents import load_catalogues, load_intents, split_intent_paths


def intent_data(**overrides):
    return {
        "intent_id": "docs", "topic": "permesso", "intent_type": "documents",
        "title": "Документы", "answer": "Подготовьте копию паспорта.", "status": "official",
        "source_urls": ["https://example.org/docs"], "confirmations": 2,
        "first_seen": "2026-09-01", "last_seen": "2026-09-10", "valid_for_academic_year": None,
        "language": "ru", "supporting_message_ids": ["synthetic"],
        "examples": ["Какие документы нужны?"], "not_confused_with": [],
        "clarifying_question": "Вы подаёте впервые?", "existing_card_id": "old-docs",
        "sample_replies": ["Synthetic example reply"], **overrides,
    }


def write_intents(path, *rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def intents(tmp_path):
    return load_intents(write_intents(
        tmp_path / "intents.jsonl", intent_data(not_confused_with=["timing"]),
        intent_data(intent_id="timing", title="Сроки", status="student_experience", source_urls=[],
                    examples=["Когда подавать?"], answer="Проверьте дату подачи.", clarifying_question=None),
        intent_data(intent_id="fees", title="Сборы", status="needs_answer", source_urls=[],
                    examples=["Какая пошлина?"], answer=None),
    ))


@pytest.mark.parametrize("overrides, message", [
    ({"examples": []}, "examples must be non-empty"),
    ({"source_urls": []}, "official requires at least one source URL"),
    ({"source_urls": ["invalid private text"]}, "source_urls must contain absolute HTTP or HTTPS"),
    ({"status": "needs_answer"}, "needs_answer requires answer to be null"),
    ({"not_confused_with": ["missing-id"]}, "unknown not_confused_with intent id: missing-id"),
])
def test_loader_reports_source_line_without_message_text(tmp_path, overrides, message):
    path = write_intents(tmp_path / "intents.jsonl", intent_data(**overrides))
    with pytest.raises(ValueError, match=f"intents.jsonl:1: {message}") as error:
        load_intents(path)
    assert "invalid private text" not in str(error.value)


def test_duplicate_intent_ids(tmp_path):
    path = write_intents(tmp_path / "intents.jsonl", intent_data(), intent_data())
    with pytest.raises(ValueError, match="intents.jsonl:2: duplicate intent id"):
        load_intents(path)


def test_rank_fusion_and_aggregation(intents):
    scores = reciprocal_rank_fusion([0, 1], [2, 1], k=1)
    assert scores == pytest.approx({0: 1 / 2, 1: 2 / 3, 2: 1 / 2})
    hits = aggregate_intents(intents, [0, 0, 0, 0, 1], {0: 1, 1: .9, 2: .8, 3: .1, 4: .98})
    assert [hit.intent.intent_id for hit in hits] == ["docs", "timing"]
    assert hits[0].score == pytest.approx(1 + .1 * .9)


class FakeEmbedder:
    model_name = "fake-e5"
    dimension = 2

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.array([[0, 1] if "Сроки" in text or "подавать" in text else [1, 0] for text in texts])


def test_index_embeds_examples_and_titles_and_reuses_disk_cache(tmp_path, intents):
    embedder = FakeEmbedder()
    index = IntentIndex(intents, embedder, cache_dir=tmp_path)
    result = index.rank("Когда подавать?")
    assert set(embedder.calls[0]) == {
        "query: Какие документы нужны?", "query: Когда подавать?", "query: Какая пошлина?",
        "query: Документы", "query: Сроки", "query: Сборы",
    }
    assert embedder.calls[1] == ["query: Когда подавать?"]
    assert all(hits[0].intent.intent_id == "timing" for hits in result.rankings.values())
    assert index.rank("астрономия").rankings["bm25"] == ()
    warm = FakeEmbedder()
    IntentIndex(intents, warm, cache_dir=tmp_path)
    assert warm.calls == []


def test_index_can_return_eight_intents_with_the_same_top_five(tmp_path, intents):
    catalogue = [replace(intents[0], intent_id=f"intent_{i}") for i in range(9)]
    index = IntentIndex(catalogue, FakeEmbedder(), cache_dir=tmp_path)
    default = index.rank("Какие документы нужны?").rankings["hybrid"]
    extended = index.rank("Какие документы нужны?", k=8).rankings["hybrid"]
    assert len(default) == 5
    assert len(extended) == 8
    assert extended[:5] == default


def test_top_one_requires_score_and_margin(intents):
    selector = TopOneSelector(min_score=.9, min_margin=.05)
    assert selector.select("?", [IntentHit(intents[0], .89)]) == Decision("none")
    assert selector.select("?", [IntentHit(intents[0], .95), IntentHit(intents[1], .93)]) == Decision("none")
    assert selector.select("?", [IntentHit(intents[0], .95), IntentHit(intents[1], .85)]) == Decision("answer", ("docs",))


@pytest.mark.parametrize("raw", [
    '```json\n{"decision":"none","intent_ids":[]}\n```', 'null',
    '{"decision":"answer","intent_ids":["invented"]}',
    '{"decision":"none","intent_ids":["docs"]}',
    '{"decision":"clarify","intent_ids":[]}',
    '{"decision":"multi","intent_ids":["docs","docs"]}',
    '{"decision":"multi","intent_ids":["docs","timing","fees"]}',
    '{"decision":"answer","decision":"none","intent_ids":[]}',
    '{"decision":"none","intent_ids":[],"answer":"Invented"}',
])
def test_strict_json_rejects_invalid_decisions(raw):
    with pytest.raises(ValueError):
        validate_decision(raw, {"docs", "timing", "fees"})


class FakeLLM:
    model = "fake-llm"

    def __init__(self, result):
        self.result = result
        self.calls = []

    def generate_json(self, system, prompt, *, schema, temperature):
        self.calls.append((system, json.loads(prompt), schema, temperature))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_llm_selection_uses_candidates_only_and_caches_normalized_questions(tmp_path, intents):
    hits = [IntentHit(intent, .93) for intent in intents]
    llm = FakeLLM('{"decision":"multi","intent_ids":["docs","timing"]}')
    selector = LLMSelector(llm, cache_dir=tmp_path)
    expected = Decision("multi", ("docs", "timing"))
    assert selector.select(" ДОКУМЕНТЫ и  сроки? ", hits) == expected
    _, prompt, _, temperature = llm.calls[0]
    assert temperature == 0
    assert set(prompt["candidates"][0]) == {"id", "title", "examples", "not_confused_with"}
    assert prompt["candidates"][0]["not_confused_with"] == ["timing"]
    assert LLMSelector(llm, cache_dir=tmp_path).select("документы и сроки?", hits) == expected
    assert len(llm.calls) == 1


@pytest.mark.parametrize("result", [TimeoutError("private text"), '{"decision":"answer","intent_ids":["bad"]}'])
def test_failed_llm_selection_refuses_without_caching_error(tmp_path, intents, result):
    llm = FakeLLM(result)
    cache_dir = tmp_path / "selections"
    selector = LLMSelector(llm, cache_dir=cache_dir, max_retries=0)
    assert selector.select("Вопрос", [IntentHit(intents[0], 1)]) == Decision("none")
    assert selector.provider_errors == 1
    assert not cache_dir.exists()


def test_llm_retries_rate_limit_and_timeout_then_caches_eight_candidates(tmp_path, intents):
    from google.genai.errors import ClientError
    from httpx import ReadTimeout

    from messina_info.llm import LLMProviderError

    simulated_time = 0.0
    starts = []
    waits = []
    llm = FakeLLM(None)
    generate = llm.generate_json
    outcomes = iter((ClientError(429, {"message": "per minute"}), ReadTimeout("private request"),
                     '{"decision":"none","intent_ids":[]}'))

    def sleep(seconds):
        nonlocal simulated_time
        simulated_time += seconds
        waits.append(seconds)

    def generate_with_failure(*args, **kwargs):
        starts.append(simulated_time)
        llm.result = next(outcomes)
        try:
            return generate(*args, **kwargs)
        except Exception as exc:
            raise LLMProviderError("wrapped") from exc

    llm.generate_json = generate_with_failure
    hits = [IntentHit(replace(intents[0], intent_id=f"intent_{i}"), 1) for i in range(9)]
    selector = LLMSelector(llm, cache_dir=tmp_path, max_rps=.2, sleep=sleep,
                           clock=lambda: simulated_time, jitter=lambda low, high: high / 2)
    assert selector.select_strict("ДЕМО?", hits) == Decision("none")
    assert starts == [0, 5, 11]
    assert waits == [3, 2, 6]
    assert selector.error_counts == {"rate_limit": 1, "timeout": 1}
    assert selector.provider_calls == 3
    assert selector.provider_errors == 0
    assert len(llm.calls[-1][1]["candidates"]) == 8
    resumed = LLMSelector(llm, cache_dir=tmp_path)
    assert resumed.select_strict("демо?", hits) == Decision("none")
    assert resumed.provider_calls == 0 and resumed.cache_hits == 1


@pytest.mark.parametrize("code, message, kind", [
    (429, "quota per day", "quota_exhausted"),
    (400, "API_KEY_INVALID private key", "invalid_key_or_model"),
    (404, "model missing", "invalid_key_or_model"),
    (503, "private request", "server_5xx"),
    (418, "private request", "other"),
])
def test_llm_reports_safe_error_classes(tmp_path, intents, code, message, kind):
    from google.genai.errors import APIError

    llm = FakeLLM(APIError(code, {"message": message}))
    cache_dir = tmp_path / "selections"
    selector = LLMSelector(llm, cache_dir=cache_dir, sleep=lambda _: None)
    with pytest.raises(IntentSelectionError, match=f"^{kind}$"):
        selector.select_strict("private question", [IntentHit(intents[0], 1)])
    assert selector.error_counts == {kind: 3 if kind == "server_5xx" else 1}
    assert not cache_dir.exists()


def test_llm_invalid_json_is_not_cached_or_retried(tmp_path, intents):
    llm = FakeLLM("private malformed response")
    cache_dir = tmp_path / "selections"
    selector = LLMSelector(llm, cache_dir=cache_dir)
    hits = [IntentHit(intents[0], 1)]
    with pytest.raises(IntentSelectionError, match="^invalid_json$"):
        selector.select_strict("question", hits)
    assert selector.provider_calls == 1 and selector.error_counts == {"invalid_json": 1}
    assert not cache_dir.exists()
    llm.result = '{"decision":"none","intent_ids":[]}'
    assert selector.select_strict("question", hits) == Decision("none")
    llm.model = "different-model"
    assert selector.select_strict("question", hits) == Decision("none")
    assert selector.provider_calls == 3


def test_llm_bypasses_cache_reads_but_writes_fresh_response(tmp_path, intents):
    llm = FakeLLM('{"decision":"none","intent_ids":[]}')
    hits = [IntentHit(intents[0], 1)]
    LLMSelector(llm, cache_dir=tmp_path).select_strict("question", hits)

    llm.result = '{"decision":"answer","intent_ids":["docs"]}'
    selector = LLMSelector(llm, cache_dir=tmp_path, read_cache=False)
    attempts = []
    expected = Decision("answer", ("docs",))
    assert selector.select_strict("question", hits, on_attempt=attempts.append) == expected
    assert len(attempts) == 1 and selector.provider_calls == 1 and selector.cache_hits == 0
    assert selector.select_strict("question", hits, cache_only=True) == expected
    assert LLMSelector(llm, cache_dir=tmp_path).select_strict("question", hits, cache_only=True) == expected
    assert len(llm.calls) == 2


@pytest.mark.parametrize("decision, fragments", [
    (Decision("answer", ("docs",)), ["Подготовьте копию паспорта.", "Официальная информация",
                                    "по сообщениям за 01.09.2026 — 10.09.2026", "https://example.org/docs"]),
    (Decision("answer", ("fees",)), ["По этой теме пока нет информации."]),
    (Decision("clarify", ("docs",)), ["Вы подаёте впервые?"]),
    (Decision("clarify", ("timing",)), ["Уточните, пожалуйста"]),
    (Decision("multi", ("docs", "timing")), ["Официальная информация", "По опыту студентов, не официально"]),
    (Decision("none"), ["У меня нет проверенной информации по этому вопросу"]),
])
def test_demo_renders_decisions_and_only_logs_refusals(tmp_path, intents, decision, fragments):
    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path / "embeddings")

    class FixedSelector:
        def select(self, question, candidates):
            return decision

    path = tmp_path / "unanswered.jsonl"
    demo = IntentDemo(index, FixedSelector(), unanswered_path=path)
    reply = demo.reply("Вопрос\nс переносом")
    assert reply.text.startswith("ДЕМО: данные черновые и ещё не проверены.\n")
    assert all(fragment in reply.text for fragment in fragments)
    if decision.kind == "none":
        assert json.loads(path.read_text(encoding="utf-8")) == {"question": "Вопрос\nс переносом"}
    else:
        assert not path.exists()


def test_gemini_selector_uses_one_structured_request(monkeypatch, tmp_path, intents):
    from messina_info.llm import GeminiProvider

    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text='{"decision":"answer","intent_ids":["docs"]}')

    provider = GeminiProvider(model="gemini-2.5-flash")
    monkeypatch.setattr(provider, "_load_client", lambda: SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content),
    ))
    selector = LLMSelector(provider, cache_dir=tmp_path)
    assert selector.select("Пример вопроса", [IntentHit(intents[0], 1)]) == Decision("answer", ("docs",))
    call, = calls
    config = call["config"]
    assert config.temperature == 0
    assert config.response_mime_type == "application/json"
    assert config.http_options.retry_options.attempts == 1


def test_cli_dispatches_intent_catalogue_and_selector(monkeypatch, tmp_path):
    from messina_info import cli

    calls = []
    monkeypatch.setattr(cli, "load_local_dotenv", lambda: None)
    monkeypatch.setattr(cli, "_provider", lambda model: FakeEmbedder())
    monkeypatch.setattr(cli, "build_intent_demo", lambda *args, **kwargs: calls.append(args + (kwargs,)))
    monkeypatch.setattr("builtins.input", lambda _: "/exit")
    path = tmp_path / "intents.jsonl"
    assert cli.main(["cards-demo", "--intents", str(path), "--selector", "llm", "--min-margin", ".15"]) == 0
    assert calls[0][0] == [path]
    assert calls[0][2] == "llm"
    assert calls[0][4] == .15
    assert calls[0][5] == {"method": "rrf"}


def test_telegram_cards_mode_dispatches_intent_service(monkeypatch, tmp_path):
    from messina_info import telegram_bot
    from messina_info.bot_settings import CardsBotSettings

    service = object()
    calls = []
    settings = CardsBotSettings("123:token", (tmp_path / "intents.jsonl",), "fake-e5", .9, .1)
    monkeypatch.setattr(telegram_bot, "load_local_dotenv", lambda: None)
    monkeypatch.setattr(telegram_bot, "load_bot_settings", lambda: settings)
    monkeypatch.setattr(telegram_bot, "build_intent_demo",
                        lambda *args, **kwargs: calls.append(args + (kwargs,)) or service)
    monkeypatch.setattr(telegram_bot, "build_application", lambda token, selected: SimpleNamespace(
        run_polling=lambda: calls.append((token, selected)),
    ))
    telegram_bot.main(["--selector", "llm"])
    assert calls[0][0] == settings.cards_paths
    assert calls[0][2:] == ("llm", .9, .1, {"method": "rrf", "llm_timeout": 10.0, "llm_retries": 0})
    assert calls[1] == (settings.telegram_token, service)


def test_llm_selection_cache_is_invalidated_when_prompt_changes(tmp_path, intents, monkeypatch):
    import messina_info.intent_demo as demo

    hits = [IntentHit(intent, .93) for intent in intents]
    llm = FakeLLM('{"decision":"answer","intent_ids":["docs"]}')
    assert LLMSelector(llm, cache_dir=tmp_path).select("документы?", hits) == Decision("answer", ("docs",))
    monkeypatch.setattr(demo, "_PROMPT_VERSION", "changed-prompt")
    monkeypatch.setattr(demo, "_SYSTEM", "changed prompt")
    assert LLMSelector(llm, cache_dir=tmp_path).select("документы?", hits) == Decision("answer", ("docs",))
    assert len(llm.calls) == 2


def test_load_catalogues_merges_files(tmp_path):
    first = write_intents(tmp_path / "first.jsonl", intent_data())
    second = write_intents(tmp_path / "second.jsonl", intent_data(intent_id="grant", topic="scholarship"))
    assert [intent.intent_id for intent in load_catalogues((first, second))] == ["docs", "grant"]
    assert [intent.intent_id for intent in load_catalogues(first)] == ["docs"]


def test_load_catalogues_rejects_ids_shared_between_files(tmp_path):
    first = write_intents(tmp_path / "first.jsonl", intent_data())
    second = write_intents(tmp_path / "second.jsonl", intent_data())
    with pytest.raises(ValueError, match="already used in another catalogue: docs"):
        load_catalogues((first, second))


def test_split_intent_paths():
    assert split_intent_paths(os.pathsep.join(["a.jsonl", " b.jsonl", ""])) == (Path("a.jsonl"), Path("b.jsonl"))
    with pytest.raises(ValueError, match="No intent catalogue paths"):
        split_intent_paths(os.pathsep)


def test_freshness_dates_are_optional_and_parsed(tmp_path):
    path = write_intents(tmp_path / "intents.jsonl", intent_data(checked_at="2026-12-10", valid_until="2027-06-30"))
    intent, = load_intents(path)
    assert (intent.checked_at, intent.valid_until) == (date(2026, 12, 10), date(2027, 6, 30))
    plain, = load_intents(write_intents(tmp_path / "plain.jsonl", intent_data()))
    assert (plain.checked_at, plain.valid_until) == (None, None)


@pytest.mark.parametrize("name, value", [("checked_at", "10.12.2026"), ("valid_until", 2027)])
def test_loader_rejects_invalid_freshness_dates(tmp_path, name, value):
    path = write_intents(tmp_path / "intents.jsonl", intent_data(**{name: value}))
    with pytest.raises(ValueError, match=f"{name} must be a date"):
        load_intents(path)


def test_answer_warns_only_after_valid_until(tmp_path):
    from messina_info.intent_demo import _format_intent

    path = write_intents(tmp_path / "intents.jsonl", intent_data(checked_at="2026-12-10", valid_until="2027-06-30"))
    intent, = load_intents(path)
    last_day = _format_intent(intent, today=date(2027, 6, 30))
    expired = _format_intent(intent, today=date(2027, 7, 1))
    assert "проверено 10.12.2026" in last_day and "могла устареть" not in last_day
    assert expired.startswith("⚠️ Информация могла устареть: она действовала до 30.06.2027.")
    assert expired.endswith(last_day)


@pytest.mark.parametrize("reply, expected", [(TimeoutError("synthetic"), True), ('{"decision":"none","intent_ids":[]}', False)])
def test_demo_says_unavailable_instead_of_refusing_on_provider_failure(tmp_path, intents, reply, expected):
    from messina_info.intent_demo import REFUSAL, UNAVAILABLE

    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path / "vectors")
    selector = LLMSelector(FakeLLM(reply), cache_dir=tmp_path / "selections", max_retries=0)
    unanswered, answers = tmp_path / "unanswered.jsonl", tmp_path / "answers.jsonl"
    text = IntentDemo(index, selector, unanswered_path=unanswered, answers_path=answers).reply("Документы?").text
    assert (UNAVAILABLE in text) is expected and (REFUSAL in text) is not expected
    assert unanswered.exists() is not expected
    row = json.loads(answers.read_text(encoding="utf-8"))
    assert row["decision"] == ("unavailable" if expected else "none")
    assert set(row) == {"at", "question", "decision", "intent_ids"}


def test_sum_retrieval_scores_are_bounded_and_match_stemmed_words(tmp_path, intents):
    from messina_info.intent_retrieval import stemmed_tokens

    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path, method="sum")
    hits = index.rank("Когда подаваться?").rankings["hybrid"]
    assert hits[0].intent.intent_id == "timing"
    assert all(0 <= hit.score <= 1 for hit in hits)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    # "подаваться" and "подавать" share a stem; chat spellings map to one form.
    assert stemmed_tokens("подаваться")[0] == stemmed_tokens("подавать")[0]
    assert stemmed_tokens("внж ричевуту") == stemmed_tokens("permesso ricevuta")
    # Frequent group spellings (counted over the group export, not single messages).
    assert stemmed_tokens("степу доки иззе фингер") == stemmed_tokens("стипендию документы isee отпечатки")


def test_query_prefix_follows_the_model_family(tmp_path, intents):
    from messina_info.intent_retrieval import query_prefix

    assert query_prefix("intfloat/multilingual-e5-small") == "query: "
    assert query_prefix("BAAI/bge-m3") == ""
    embedder = FakeEmbedder()
    embedder.model_name = "fake-bge"
    IntentIndex(intents, embedder, cache_dir=tmp_path, method="sum").rank("Сроки")
    assert embedder.calls[-1] == ["Сроки"]


def test_unknown_retrieval_method_is_rejected(tmp_path, intents):
    with pytest.raises(ValueError, match="retrieval method"):
        IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path, method="magic")


class _FixedSelector:
    def __init__(self, decision):
        self.decision = decision

    def select(self, question, candidates):
        return self.decision


def test_refusal_offers_answered_cards_as_choices_above_the_floor(tmp_path, intents):
    from messina_info.intent_demo import CHOICE_PROMPT, REFUSAL

    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path / "vectors")
    demo = IntentDemo(index, _FixedSelector(Decision("none")), unanswered_path=tmp_path / "u.jsonl",
                      choice_min_score=0.0)
    reply = demo.reply("Документы?")
    assert CHOICE_PROMPT in reply.text and REFUSAL not in reply.text
    assert [intent.intent_id for intent in reply.choices] == ["docs", "timing"]  # needs_answer card is not offered
    assert (tmp_path / "u.jsonl").exists()  # still logged for the catalogue backlog

    no_floor = IntentDemo(index, _FixedSelector(Decision("none")), unanswered_path=tmp_path / "u2.jsonl")
    assert no_floor.reply("Документы?").choices == ()
    high = IntentDemo(index, _FixedSelector(Decision("none")), unanswered_path=tmp_path / "u3.jsonl",
                      choice_min_score=1.01)
    assert REFUSAL in high.reply("Документы?").text


def test_answer_has_no_choices_and_card_reply_renders_the_picked_card(tmp_path, intents):
    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path / "vectors")
    answers = tmp_path / "answers.jsonl"
    demo = IntentDemo(index, _FixedSelector(Decision("answer", ("docs",))), unanswered_path=tmp_path / "u.jsonl",
                      answers_path=answers, choice_min_score=0.0)
    assert demo.reply("Документы?").choices == ()
    text = demo.card_reply("timing")
    assert text.startswith("ДЕМО") and "Проверьте дату подачи." in text
    assert demo.card_reply("missing") is None
    rows = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["decision"] == "choice" and rows[-1]["intent_ids"] == ["timing"] and rows[-1]["question"] == ""


def test_provider_failure_offers_choices_when_available(tmp_path, intents):
    from messina_info.intent_demo import CHOICE_UNAVAILABLE

    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path / "vectors")
    selector = LLMSelector(FakeLLM(TimeoutError("synthetic")), cache_dir=tmp_path / "selections", max_retries=0)
    reply = IntentDemo(index, selector, unanswered_path=tmp_path / "u.jsonl", choice_min_score=0.0).reply("Документы?")
    assert CHOICE_UNAVAILABLE in reply.text and reply.choices


@pytest.mark.parametrize("text, marker", [("Привет", "Привет!"), ("спасибо большое", "Пожалуйста"),
                                          ("всем привет", "Привет!")])
def test_small_talk_is_answered_without_search_or_provider(tmp_path, intents, text, marker):
    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path / "vectors")

    class NeverSelector:
        def select(self, question, candidates):
            raise AssertionError("small talk must not reach the selector")

    demo = IntentDemo(index, NeverSelector(), unanswered_path=tmp_path / "u.jsonl", choice_min_score=0.0)
    reply = demo.reply(text)
    assert marker in reply.text and reply.choices == () and reply.hits == ()
    assert not (tmp_path / "u.jsonl").exists()


def test_greeting_followed_by_a_question_still_searches(tmp_path, intents):
    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path / "vectors")
    demo = IntentDemo(index, _FixedSelector(Decision("answer", ("docs",))), unanswered_path=tmp_path / "u.jsonl")
    assert demo.reply("Привет, какие документы нужны?").decision.kind == "answer"


@pytest.mark.parametrize("text", ["Привет чем можешь помочь?", "Что ты умеешь?", "What can you do?"])
def test_questions_about_the_bot_get_a_capability_reply(tmp_path, intents, text):
    from messina_info.intent_demo import CAPABILITIES

    index = IntentIndex(intents, FakeEmbedder(), cache_dir=tmp_path / "vectors")
    demo = IntentDemo(index, _FixedSelector(Decision("answer", ("docs",))), unanswered_path=tmp_path / "u.jsonl")
    reply = demo.reply(text)
    assert CAPABILITIES in reply.text and reply.hits == ()
    assert demo.reply("Чем можешь помочь с документами?").hits
