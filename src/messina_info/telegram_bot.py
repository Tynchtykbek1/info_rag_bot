"""Local long-polling Telegram Bot API application."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import cast

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ChatType
from telegram.ext import (
    Application, ApplicationBuilder, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters,
)

from .bot_settings import CardsBotSettings, create_chat_service, load_bot_settings
from .cards_demo import DEMO_NOTICE, CardsDemo
from .chat import ChatResult, ChatService
from .config import load_local_dotenv
from .dialog import Turn
from .embeddings import SentenceTransformerEmbeddingProvider
from .intent_demo import CHAT_LLM_TIMEOUT_SECONDS, SELECTOR_CHOICES, IntentDemo, build_intent_demo
from .rag import Language


logger = logging.getLogger(__name__)
_PRIVATE_ONLY = "Please use this bot in a private chat."
_SUPPORTED_LANGUAGES = {"ru", "en", "it"}
_HELP = {
    "ru": "Я отвечаю по сообщениям Messina Info на русском, английском и итальянском. Можно задавать уточняющие вопросы. /language ru|en|it выбирает язык, /reset очищает историю. Ответы содержат ссылки на источники и могут быть неточными.",
    "en": "I answer from Messina Info messages in Russian, English, and Italian. You can ask follow-up questions. Use /language ru|en|it to choose a language and /reset to clear history. Answers include source links and may be inaccurate.",
    "it": "Rispondo usando i messaggi di Messina Info in russo, inglese e italiano. Puoi fare domande successive. Usa /language ru|en|it per scegliere la lingua e /reset per cancellare la cronologia. Le risposte includono link alle fonti e possono essere inesatte.",
}
_INVALID_TEXT = {"ru": "Пожалуйста, отправьте текстовый вопрос.", "en": "Please send a text question.", "it": "Invia una domanda di testo, per favore."}
_TEMPORARY_ERROR = {"ru": "Произошла временная ошибка. Попробуйте ещё раз позже.", "en": "A temporary error occurred. Please try again later.", "it": "Si è verificato un errore temporaneo. Riprova più tardi."}
_EXPERIENCE_SOURCE = {"ru": "опыт студентов из группы (неофициально)",
                      "en": "students' experience from the group (unofficial)",
                      "it": "esperienza degli studenti nel gruppo (non ufficiale)"}
_CHOICE_PREFIX = "card:"
_NONE_OF_THESE = "Ничего из этого"
_NONE_REPLY = "Понял. Попробуйте переформулировать вопрос или спросите в группе."
_BUTTON_TEXT_LIMIT = 60
_TURN = "dialog_turn"
_RESET = {"ru": "История очищена.", "en": "Conversation history cleared.", "it": "Cronologia della conversazione cancellata."}


def _language(update: Update, context: ContextTypes.DEFAULT_TYPE) -> Language:
    selected = context.chat_data.get("language")
    if selected in _SUPPORTED_LANGUAGES:
        return cast(Language, selected)
    # The script of the message itself beats the Telegram client language: many
    # students keep the app in English but write in Russian.
    text = getattr(update.effective_message, "text", None) or ""
    if any("а" <= char.lower() <= "я" or char.lower() == "ё" for char in text):
        return "ru"
    user_code = (getattr(update.effective_user, "language_code", None) or "").lower()
    for language in ("ru", "en", "it"):
        if user_code.startswith(language):
            return cast(Language, language)
    return "en"


def _service(context: ContextTypes.DEFAULT_TYPE) -> ChatService:
    return cast(ChatService, context.application.bot_data["chat_service"])


def _cards_service(context: ContextTypes.DEFAULT_TYPE) -> IntentDemo | CardsDemo | None:
    return context.application.bot_data.get("cards_demo")


async def _private(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    if update.effective_chat is not None and update.effective_chat.type == ChatType.PRIVATE:
        return True
    if update.effective_message is not None:
        await update.effective_message.reply_text(
            "Пожалуйста, напишите боту в личном чате." if _cards_service(context) is not None else _PRIVATE_ONLY,
        )
    return False


async def _allowed(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    allowed = context.application.bot_data.get("allowed_users")
    user_id = getattr(update.effective_user, "id", None)
    if not allowed or user_id in allowed:
        return True
    if update.effective_message is not None:
        await update.effective_message.reply_text(
            f"Бот пока в закрытом тесте. Чтобы получить доступ, передайте организатору ваш номер: {user_id}",
        )
    return False


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if await _private(update, context) and await _allowed(update, context):
        help_text = (
            f"{DEMO_NOTICE}\n\nЗадайте вопрос о студенческом ВНЖ в Мессине или о стипендии ERSU. "
            "Каждый вопрос обрабатывается отдельно, поэтому пишите его полностью.\n\n"
            "Это тест: текст вопросов и ответ бота сохраняются без вашего имени, чтобы находить ошибки. "
            "Не пишите личные данные (номера документов, адреса, телефоны)."
            if _cards_service(context) is not None else _HELP[_language(update, context)]
        )
        await update.effective_message.reply_text(help_text)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await start_command(update, context)


async def language_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _private(update, context):
        return
    if _cards_service(context) is not None:
        await update.effective_message.reply_text("В демо-режиме ответы на русском языке.")
        return
    requested = context.args[0].lower() if len(context.args) == 1 else ""
    if requested not in _SUPPORTED_LANGUAGES:
        await update.effective_message.reply_text("Usage: /language ru|en|it")
        return
    context.chat_data["language"] = requested
    confirmations = {"ru": "Выбран русский язык.", "en": "English selected.", "it": "Lingua italiana selezionata."}
    await update.effective_message.reply_text(confirmations[requested])


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _private(update, context):
        return
    if _cards_service(context) is not None:
        await update.effective_message.reply_text("Демо не хранит историю разговора.")
        return
    language = _language(update, context)
    try:
        await asyncio.to_thread(
            _service(context).reset,
            platform="telegram",
            external_chat_id=str(update.effective_chat.id),
            external_user_id=str(update.effective_user.id) if update.effective_user else None,
            language=language,
        )
    except Exception as exc:
        logger.error("Chat reset failed: %s", type(exc).__name__)
        await update.effective_message.reply_text(_TEMPORARY_ERROR[language])
        return
    await update.effective_message.reply_text(_RESET[language])


async def _typing_loop(context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> None:
    while True:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        await asyncio.sleep(4)


def format_chat_result(result: ChatResult, language: Language) -> str:
    lines: list[str] = []
    for source in result.rag_answer.sources:
        if getattr(source, "kind", "channel") != "channel":
            line = _EXPERIENCE_SOURCE[language]
        else:
            line = source.source_url
        if line and line not in lines:
            lines.append(line)
    if not lines:
        return result.rag_answer.answer
    return result.rag_answer.answer + "\n\nSources:\n" + "\n".join(f"• {line}" for line in lines)


def choice_keyboard(choices: Sequence[object]) -> InlineKeyboardMarkup | None:
    """One button per offered card plus "none of these"; callback data stays under Telegram's 64 bytes."""
    if not choices:
        return None
    rows = [[InlineKeyboardButton(_shorten(intent.title), callback_data=_CHOICE_PREFIX + intent.intent_id)]
            for intent in choices]
    rows.append([InlineKeyboardButton(_NONE_OF_THESE, callback_data=_CHOICE_PREFIX)])
    return InlineKeyboardMarkup(rows)


def _shorten(title: str) -> str:
    return title if len(title) <= _BUTTON_TEXT_LIMIT else title[:_BUTTON_TEXT_LIMIT - 1].rstrip() + "…"


async def handle_choice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    cards = _cards_service(context)
    if query is None:
        return
    await query.answer()
    if cards is None or not hasattr(cards, "card_reply") or not await _private(update, context) \
            or not await _allowed(update, context):
        return
    intent_id = (query.data or "").removeprefix(_CHOICE_PREFIX)
    text = cards.card_reply(intent_id) if intent_id else _NONE_REPLY
    turn = context.chat_data.get(_TURN)
    if intent_id and text is not None and turn is not None:
        context.chat_data[_TURN] = Turn(turn.question, (intent_id,), time.monotonic())
    with contextlib.suppress(Exception):
        await query.edit_message_reply_markup(reply_markup=None)
    if text is None:
        return
    for part in split_message(text):
        try:
            await query.message.reply_text(part)
        except Exception as exc:
            logger.error("Telegram send failed: %s", type(exc).__name__)
            break


def _cards_reply(cards: IntentDemo | CardsDemo, chat_data: dict, query: str) -> object:
    """Answer with the chat's last turn in mind; the memory lives only in this process."""
    now = time.monotonic()
    turn = chat_data.get(_TURN)
    if turn is None or not turn.fresh(now):
        reply = cards.reply(query)
    else:
        links = getattr(cards, "links_reply", None)
        text = links(query, turn.intent_ids) if links else None
        if text is not None:
            return SimpleNamespace(text=text, choices=())
        reply = cards.reply(query, previous=turn.question)
    topic = getattr(reply, "topic_question", None)
    if topic:  # greetings and other non-topics keep the earlier turn
        chosen = reply.decision.intent_ids or tuple(intent.intent_id for intent in reply.choices[:1])
        chat_data[_TURN] = Turn(topic, chosen, now)
    return reply


def split_message(text: str, max_length: int = 4000) -> list[str]:
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
        raise ValueError("max_length must be a positive integer")
    return [text[pos:pos + max_length] for pos in range(0, len(text), max_length)] if text else []


async def handle_question(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _private(update, context) or not await _allowed(update, context):
        return
    cards = _cards_service(context)
    language = "ru" if cards is not None else _language(update, context)
    message = update.effective_message
    query = message.text if message is not None else None
    if not isinstance(query, str) or not query.strip():
        await message.reply_text(_INVALID_TEXT[language])
        return
    chat_id = update.effective_chat.id
    typing_task = asyncio.create_task(_typing_loop(context, chat_id))
    try:
        if cards is not None:
            reply = await asyncio.to_thread(_cards_reply, cards, context.chat_data, query)
        else:
            result = await asyncio.to_thread(
                _service(context).reply,
                platform="telegram",
                external_chat_id=str(chat_id),
                external_user_id=str(update.effective_user.id) if update.effective_user else None,
                query=query,
                language=language,
            )
    except Exception as exc:
        logger.error("Question handling failed: %s", type(exc).__name__)
        await message.reply_text(_TEMPORARY_ERROR[language])
        return
    finally:
        typing_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await typing_task
    if cards is not None:
        prefix = DEMO_NOTICE + "\n\n"
        parts = [prefix + part for part in split_message(reply.text.removeprefix(prefix), 4000 - len(prefix))]
    else:
        parts = split_message(format_chat_result(result, language))
    keyboard = choice_keyboard(getattr(reply, "choices", ())) if cards is not None else None
    for number, part in enumerate(parts, 1):
        try:
            if keyboard is not None and number == len(parts):
                await message.reply_text(part, reply_markup=keyboard)
            else:
                await message.reply_text(part)
        except Exception as exc:
            logger.error("Telegram send failed: %s", type(exc).__name__)
            break


def build_application(token: str, chat_service: ChatService | IntentDemo | CardsDemo) -> Application:
    if not isinstance(token, str) or not token.strip():
        raise ValueError("token must not be empty")
    app = ApplicationBuilder().token(token.strip()).concurrent_updates(False).build()
    key = "cards_demo" if isinstance(chat_service, (IntentDemo, CardsDemo)) else "chat_service"
    app.bot_data[key] = chat_service
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("language", language_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_question))
    app.add_handler(CallbackQueryHandler(handle_choice, pattern=f"^{_CHOICE_PREFIX}"))
    return app


def main(argv: Sequence[str] | None = None) -> None:
    load_local_dotenv()
    settings = load_bot_settings()
    if isinstance(settings, CardsBotSettings):
        parser = argparse.ArgumentParser(prog="messina-info-bot")
        parser.add_argument("--selector", choices=SELECTOR_CHOICES, default=settings.selector)
        args = parser.parse_args(argv)
        try:
            service = build_intent_demo(
                settings.cards_paths, SentenceTransformerEmbeddingProvider(settings.embedding_model),
                args.selector, settings.min_score, settings.min_margin, method=settings.retrieval_method,
                llm_timeout=CHAT_LLM_TIMEOUT_SECONDS, llm_retries=0,
            )
        except ValueError as exc:
            raise SystemExit(f"Ошибка запуска демо. {exc}") from None
        if isinstance(service, IntentDemo):
            service.warm_up()
    else:
        service = create_chat_service(settings)
    application = build_application(settings.telegram_token, service)
    if isinstance(settings, CardsBotSettings):
        if settings.allowed_users:
            application.bot_data["allowed_users"] = settings.allowed_users
        else:
            logger.warning("MESSINA_ALLOWED_USERS is empty: anyone who finds the bot can use the Gemini quota")
    application.run_polling()
