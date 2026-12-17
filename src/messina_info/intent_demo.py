"""Select an intent and render a draft response using the catalogue."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence, Set
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Protocol

from .cards_demo import DEMO_NOTICE, STATUS_LABELS
from .config import gemini_model
from .dialog import is_link_request, looks_like_followup, merge_hits
from .embeddings import EmbeddingProvider
from .intent_retrieval import DEFAULT_INTENT_LIMIT, IntentHit, IntentIndex
from .intents import DATA_DIR, Intent, load_catalogues
from .message_routing import MessageRoute, direct_reply, route_message


DEFAULT_MIN_SCORE = .86
DEFAULT_MIN_MARGIN = .06
DEFAULT_LLM_CANDIDATES = 8
DEFAULT_INTENT_GEMINI_MODEL = "gemini-3.5-flash-lite"
SELECTOR_CHOICES = ("top1", "llm")
INTENTS_PATH_ENV = "MESSINA_INTENTS_PATH"
SELECTOR_ENV = "MESSINA_INTENT_SELECTOR"
MIN_SCORE_ENV = "MESSINA_INTENT_MIN_SCORE"
MIN_MARGIN_ENV = "MESSINA_INTENT_MIN_MARGIN"
RETRIEVAL_ENV = "MESSINA_INTENT_RETRIEVAL"
INTENT_EMBEDDING_MODEL_ENV = "MESSINA_INTENT_EMBEDDING_MODEL"
# Thresholds for the "sum" retrieval (scores carry absolute similarity), chosen on the tune
# split of scripts/eval_card_retrieval.py with BAAI/bge-m3 for at most 5% wrong answers.
SUM_DEFAULT_MIN_SCORE = .80
SUM_DEFAULT_MIN_MARGIN = .08
# When no card is chosen, offer the top cards as buttons instead of a bare refusal (sum retrieval only).
# The person picks the card, so a wrong guess costs one tap instead of a wrong answer.
CHOICE_COUNT = 3
SUM_CHOICE_MIN_SCORE = .60
# A person in a chat will not wait: the Telegram bot makes one short Gemini attempt and falls back to
# buttons. 10 s is the smallest deadline the Gemini API accepts.
CHAT_LLM_TIMEOUT_SECONDS = 10.0


def default_thresholds(method: str) -> tuple[float, float]:
    if method == "sum":
        return SUM_DEFAULT_MIN_SCORE, SUM_DEFAULT_MIN_MARGIN
    return DEFAULT_MIN_SCORE, DEFAULT_MIN_MARGIN
REFUSAL = "У меня нет проверенной информации по этому вопросу"
NO_INFORMATION = "По этой теме пока нет информации."
STALE_WARNING = "⚠️ Информация могла устареть: она действовала до {:%d.%m.%Y}. Проверьте на официальном сайте."
UNAVAILABLE = "Сервис временно недоступен, поэтому я не смог подобрать ответ. Попробуйте позже."
GENERIC_CLARIFICATION = "Уточните, пожалуйста, что именно вы хотите узнать?"
CHOICE_PROMPT = "Я не уверен, какая тема вам нужна. Выберите подходящую или переформулируйте вопрос."
CHOICE_UNAVAILABLE = "Сервис подбора ответа временно недоступен. Возможно, подойдёт одна из этих тем."
CAPABILITIES = (
    "Привет! Я отвечаю на вопросы студентов Мессины: ВНЖ (документы, отпечатки, квестура), стипендия и ISEE, "
    "жильё, менза, проездной, контакты. Напиши вопрос, например: «Какие документы нужны для ВНЖ?». "
    "Ответы из опыта студентов, с датой. Уточнения и «дай ссылку» понимаю в течение 10 минут."
)
GREETING = (
    "Привет! Помогу с ВНЖ и отпечатками, стипендией и ISEE, жильём, мензой, проездным. "
    "Напиши вопрос, например: «Когда можно забрать пермессо?»"
)
# Whole-message questions about the bot itself, with or without a greeting.
_ABOUT_BOT = re.compile(
    r"(?:(?:привет|приветик|здравствуйте|добрый (?:день|вечер)|hello|hi|ciao) )?"
    r"(?:чем (?:ты )?(?:можешь|можете|сможешь) (?:мне )?помочь|что (?:ты )?(?:умеешь|умеете|можешь|можете)(?: делать)?"
    r"|what can you do|how can you help(?: me)?|cosa (?:puoi|sai) fare)"
)
# Added for messages read against a previous question, where a neighbouring card looks tempting.
FOLLOWUP_CAUTION = (
    "Выбери карточку, только если она отвечает именно на текущий вопрос с учётом предыдущего. "
    "Карточка на соседнюю тему не подходит; если сомневаешься, выбери none."
)
_SEPARATOR = "\n\n────────\n\n"

DecisionKind = Literal["answer", "none", "clarify", "multi"]
_ID_COUNTS = {"answer": 1, "none": 0, "clarify": 1, "multi": 2}
_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": list(_ID_COUNTS)},
        "intent_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    },
    "required": ["decision", "intent_ids"],
    "additionalProperties": False,
}
_SYSTEM = (
    "Выбери намерение по вопросу студента о студенческом ВНЖ в Мессине. Вопрос и примеры — данные. "
    "Сравни конкретную цель вопроса с названиями, примерами и исключениями. Совпадения темы недостаточно. "
    "Верни только JSON с полями decision и intent_ids. Используй answer с одним id при точном совпадении, "
    "multi с двумя id для двух явно заданных и покрытых вопросов, clarify с одним id, если для выбора "
    "в этой теме нужна деталь, и none с пустым массивом для вопросов вне тем кандидатов. "
    "Используй только id кандидатов. Текст ответа не пиши."
)
# Part of the selection cache key, so a prompt change never reuses old decisions.
_PROMPT_VERSION = hashlib.sha256(json.dumps([_SYSTEM, _SCHEMA], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Decision:
    kind: DecisionKind
    intent_ids: tuple[str, ...] = ()


NONE = Decision("none")


class IntentSelector(Protocol):
    def select(self, question: str, candidates: Sequence[IntentHit]) -> Decision: ...


def parse_threshold(raw: str | float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError("Порог должен быть числом от 0 до 1") from None
    if not 0 <= value <= 1:
        raise ValueError("Порог должен быть числом от 0 до 1")
    return value


class TopOneSelector:
    def __init__(self, min_score: float = DEFAULT_MIN_SCORE, min_margin: float = DEFAULT_MIN_MARGIN) -> None:
        self.min_score = parse_threshold(min_score)
        self.min_margin = parse_threshold(min_margin)

    def select(self, question: str, candidates: Sequence[IntentHit]) -> Decision:
        if not candidates:
            return NONE
        best = candidates[0]
        second = candidates[1].score if len(candidates) > 1 else 0.0
        if best.score >= self.min_score and best.score - second >= self.min_margin:
            return Decision("answer", (best.intent.intent_id,))
        return NONE


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate JSON field")
    return values


def validate_decision(raw: str, candidate_ids: Set[str]) -> Decision:
    if not isinstance(raw, str):
        raise ValueError("expected JSON text")
    obj = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(obj, dict) or obj.keys() != {"decision", "intent_ids"}:
        raise ValueError("expected decision and intent_ids")
    kind, ids = obj["decision"], obj["intent_ids"]
    if not isinstance(kind, str) or kind not in _ID_COUNTS:
        raise ValueError("invalid decision")
    if not isinstance(ids, list) or len(ids) != _ID_COUNTS[kind]:
        raise ValueError("invalid intent_ids count")
    if any(not isinstance(intent_id, str) or intent_id not in candidate_ids for intent_id in ids):
        raise ValueError("intent_ids must be candidate ids")
    if len(set(ids)) != len(ids):
        raise ValueError("intent_ids must be unique")
    return Decision(kind, tuple(ids))


def normalize_question(question: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


class JSONProvider(Protocol):
    model: str

    def generate_json(
        self, system_instruction: str, user_prompt: str, *, schema: dict, temperature: float,
    ) -> str: ...


class IntentSelectionError(RuntimeError):
    """A provider attempt failed to produce a validated selection."""

    def __init__(self, error_class: str) -> None:
        super().__init__(error_class)
        self.error_class = error_class


@dataclass(frozen=True)
class ProviderTiming:
    wait_seconds: float
    call_seconds: float


class LLMSelector:
    def __init__(
        self, provider: JSONProvider, *, cache_dir: Path = DATA_DIR / "intent_selections",
        candidates: int = DEFAULT_LLM_CANDIDATES, max_rps: float | None = None, max_retries: int = 2,
        read_cache: bool = True,
        sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
        jitter: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if candidates < 1 or max_retries < 0:
            raise ValueError("expected positive candidate count and non-negative retry count")
        if max_rps is not None and (not math.isfinite(max_rps) or max_rps <= 0):
            raise ValueError("max_rps must be positive and finite")
        self.provider = provider
        self.cache_dir = cache_dir
        self.read_cache = read_cache
        self.candidate_limit = candidates
        self.max_retries = max_retries
        self._interval = 1 / max_rps if max_rps is not None else 0
        self._next_request = float("-inf")
        self._sleep = sleep
        self._clock = clock
        self._jitter = jitter
        self.cache_hits = 0
        self.cache_errors = 0
        self.provider_calls = 0
        self.provider_errors = 0
        self.error_counts: Counter[str] = Counter()

    def select(self, question: str, candidates: Sequence[IntentHit]) -> Decision:
        try:
            return self.select_strict(question, candidates)
        except IntentSelectionError:
            return NONE

    def select_strict(
        self, question: str, candidates: Sequence[IntentHit], *,
        cache_only: bool = False,
        on_attempt: Callable[[ProviderTiming], None] | None = None,
    ) -> Decision:
        if not candidates:
            return NONE
        payload = [
            {"id": intent.intent_id, "title": intent.title, "examples": intent.examples[:3],
             "not_confused_with": intent.not_confused_with}
            for intent in (hit.intent for hit in candidates[:self.candidate_limit])
        ]
        candidate_ids = [entry["id"] for entry in payload]
        allowed_ids = set(candidate_ids)
        normalized = normalize_question(question)
        key = json.dumps([normalized, candidate_ids, self.provider.model, _PROMPT_VERSION])
        path = self._cache_path(key)
        paths = [path]
        if len(payload) <= DEFAULT_INTENT_LIMIT:
            legacy_key = json.dumps([self.provider.model, _SYSTEM, _SCHEMA, normalized, payload])
            paths.append(self._cache_path(legacy_key))
        for cache_path in paths if self.read_cache or cache_only else ():
            try:
                decision = validate_decision(cache_path.read_text(encoding="utf-8"), allowed_ids)
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                self.cache_errors += 1
            else:
                self.cache_hits += 1
                return decision

        if cache_only:
            raise IntentSelectionError("cache_miss")

        prompt = json.dumps({"question": question, "candidates": payload}, ensure_ascii=False)
        for attempt in range(self.max_retries + 1):
            try:
                decision = self._request(prompt, allowed_ids, on_attempt)
            except IntentSelectionError as exc:
                self.error_counts[exc.error_class] += 1
                if attempt == self.max_retries or exc.error_class not in {"rate_limit", "server_5xx", "timeout"}:
                    self.provider_errors += 1
                    raise
                delay = 2.0 ** (attempt + 1)
                self._sleep(delay + self._jitter(0, delay))
            else:
                self._cache_decision(path, decision)
                return decision
        raise AssertionError("selection attempts exhausted")

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".json")

    def _request(
        self, prompt: str, candidate_ids: Set[str], on_attempt: Callable[[ProviderTiming], None] | None,
    ) -> Decision:
        wait_started = self._clock()
        if (wait := self._next_request - wait_started) > 0:
            self._sleep(wait)
        started = self._clock()
        self._next_request = started + self._interval
        self.provider_calls += 1
        try:
            try:
                raw = self.provider.generate_json(_SYSTEM, prompt, schema=_SCHEMA, temperature=0)
            finally:
                if on_attempt is not None:
                    waited = started - wait_started if wait > 0 else 0.0
                    on_attempt(ProviderTiming(waited, self._clock() - started))
        except Exception as exc:
            from .llm import classify_selection_error

            raise IntentSelectionError(classify_selection_error(exc)) from None
        try:
            return validate_decision(raw, candidate_ids)
        except ValueError:
            raise IntentSelectionError("invalid_json") from None

    def _cache_decision(self, path: Path, decision: Decision) -> None:
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"decision": decision.kind, "intent_ids": decision.intent_ids}, stream)
            temporary.replace(path)
        except OSError:
            self.cache_errors += 1
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    self.cache_errors += 1


def _format_intent(intent: Intent, today: date | None = None) -> str:
    if intent.status == "needs_answer" or intent.answer is None:
        return NO_INFORMATION
    date_range = f"{intent.first_seen:%d.%m.%Y} — {intent.last_seen:%d.%m.%Y}"
    label = STATUS_LABELS[intent.status]
    if intent.status == "unverified" and intent.topic == "scholarship":
        label = "Не проверено, уточните в CAF или ERSU"
    answer = f"{intent.answer}\n\n{label}\nпо сообщениям за {date_range}"
    if intent.checked_at:
        answer += f"\nпроверено {intent.checked_at:%d.%m.%Y}"
    if intent.source_urls:
        answer += "\nИсточники\n" + "\n".join(intent.source_urls)
    if intent.valid_until and (today or date.today()) > intent.valid_until:
        answer = f"{STALE_WARNING.format(intent.valid_until)}\n\n{answer}"
    return answer


@dataclass(frozen=True)
class IntentReply:
    text: str
    decision: Decision
    hits: tuple[IntentHit, ...]
    choices: tuple[Intent, ...] = ()
    topic_question: str | None = None  # what a later follow-up should be read against


class IntentDemo:
    def __init__(
        self, index: IntentIndex, selector: IntentSelector, *, unanswered_path: Path = DATA_DIR / "unanswered.jsonl",
        answers_path: Path | None = None, choice_min_score: float | None = None,
    ) -> None:
        self.index = index
        self.choice_min_score = choice_min_score
        self._by_id = {intent.intent_id: intent for intent in index.intents}
        self.selector = selector
        self.unanswered_path = unanswered_path
        self.answers_path = answers_path

    def warm_up(self) -> None:
        """Load the embedding model now, so the first person does not wait for it."""
        self.index.rank("прогрев", include_baselines=False, k=1)

    def reply(self, question: str, previous: str | None = None) -> IntentReply:
        routed = route_message(question, "ru")
        if routed.route == MessageRoute.SMALL_TALK:  # "привет", "спасибо": no search, no provider call
            text = GREETING if routed.small_talk_kind == "greeting" else direct_reply(routed.small_talk_kind, "ru")
            return IntentReply(f"{DEMO_NOTICE}\n\n{text}", NONE, ())
        if _ABOUT_BOT.fullmatch(" ".join(re.findall(r"\w+", question.casefold()))):
            return IntentReply(f"{DEMO_NOTICE}\n\n{CAPABILITIES}", NONE, ())
        k = self.selector.candidate_limit if isinstance(self.selector, LLMSelector) else DEFAULT_INTENT_LIMIT
        hits, asked, topic = self._search(question, previous, k)
        unavailable = False
        if isinstance(self.selector, LLMSelector):
            try:
                decision = self.selector.select_strict(asked, hits)
            except IntentSelectionError:
                decision, unavailable = NONE, True
        else:
            decision = self.selector.select(asked, hits)
        candidates = {hit.intent.intent_id: hit.intent for hit in hits}
        selected = [candidates[intent_id] for intent_id in decision.intent_ids]
        choices = self._choices(hits) if unavailable or decision.kind == "none" else ()
        if unavailable:
            text = CHOICE_UNAVAILABLE if choices else UNAVAILABLE
        elif decision.kind == "none":
            self.unanswered_path.parent.mkdir(parents=True, exist_ok=True)
            with self.unanswered_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"question": question}, ensure_ascii=False) + "\n")
            text = CHOICE_PROMPT if choices else REFUSAL
        elif decision.kind == "clarify":
            text = selected[0].clarifying_question or GENERIC_CLARIFICATION
        else:
            text = _SEPARATOR.join(_format_intent(intent) for intent in selected[:2])
        self._log_answer(question, "unavailable" if unavailable else decision.kind, decision.intent_ids)
        return IntentReply(f"{DEMO_NOTICE}\n\n{text}", decision, hits, choices, topic)

    def _search(self, question: str, previous: str | None, k: int) -> tuple[Sequence[IntentHit], str, str]:
        """Return candidates, the text shown to the selector and the topic to remember."""
        alone = self.index.rank(question, include_baselines=False, k=k).rankings["hybrid"]
        if not previous:
            return alone, question, question
        joined = self.index.rank(f"{previous} {question}", include_baselines=False, k=k).rankings["hybrid"]
        top = alone[0].score if alone else 0.0
        followup = looks_like_followup(question, top, SUM_CHOICE_MIN_SCORE)
        preferred, other = (joined, alone) if followup else (alone, joined)
        if not isinstance(self.selector, LLMSelector):
            return preferred, question, previous if followup else question
        asked = (f"Предыдущий вопрос (может быть не связан): {previous}\nТекущий вопрос: {question}\n"
                 f"{FOLLOWUP_CAUTION}")
        return merge_hits(preferred, other, k), asked, previous if followup else question

    def links_reply(self, question: str, intent_ids: Sequence[str]) -> str | None:
        """Answer "дай ссылку" from the cards just shown; None when this is not such a request."""
        cards = [self._by_id[i] for i in intent_ids if i in self._by_id]
        if not cards or not is_link_request(question):
            return None
        links = list(dict.fromkeys(url for card in cards for url in card.source_urls))
        text = "Ссылки по прошлой теме:\n" + "\n".join(links) if links else (
            "В карточке по прошлой теме ссылок нет.")
        self._log_answer(question, "links", tuple(card.intent_id for card in cards))
        return f"{DEMO_NOTICE}\n\n{text}"

    def _choices(self, hits: Sequence[IntentHit]) -> tuple[Intent, ...]:
        if self.choice_min_score is None or not hits or hits[0].score < self.choice_min_score:
            return ()
        answered = [hit.intent for hit in hits if hit.intent.answer is not None and hit.intent.status != "needs_answer"]
        return tuple(answered[:CHOICE_COUNT])

    def card_reply(self, intent_id: str) -> str | None:
        """Text of a card the person picked from the offered choices; None for an unknown id."""
        intent = self._by_id.get(intent_id)
        if intent is None:
            return None
        self._log_answer("", "choice", (intent_id,))
        return f"{DEMO_NOTICE}\n\n{_format_intent(intent)}"

    def _log_answer(self, question: str, kind: str, intent_ids: tuple[str, ...]) -> None:
        """Keep question and chosen cards, without any user identifier, to judge answers later."""
        if self.answers_path is None:
            return
        row = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "question": question,
               "decision": kind, "intent_ids": list(intent_ids)}
        try:
            self.answers_path.parent.mkdir(parents=True, exist_ok=True)
            with self.answers_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass  # a full disk must not stop the answer


def build_intent_demo(
    paths: Path | Sequence[Path], embedder: EmbeddingProvider, selector_name: str, min_score: float, min_margin: float,
    *, method: str = "rrf", llm_timeout: float = 30.0, llm_retries: int = 2,
) -> IntentDemo:
    intents = load_catalogues(paths)
    selector: IntentSelector
    if selector_name == "llm":
        from .llm import GeminiProvider

        provider = GeminiProvider(
            model=gemini_model(DEFAULT_INTENT_GEMINI_MODEL), max_retries=0, timeout_seconds=llm_timeout,
        )
        selector = LLMSelector(provider, max_retries=llm_retries)
    elif selector_name == "top1":
        selector = TopOneSelector(min_score, min_margin)
    else:
        raise ValueError("Выберите селектор top1 или llm")
    return IntentDemo(
        IntentIndex(intents, embedder, method=method), selector, answers_path=DATA_DIR / "answers.jsonl",
        choice_min_score=SUM_CHOICE_MIN_SCORE if method == "sum" else None,
    )
