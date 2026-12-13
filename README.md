# Messina Info

Telegram-бот для студентов Университета Мессины. Отвечает на частые вопросы о виде на
жительство (permesso di soggiorno) и стипендии ERSU из каталога проверенных карточек
(«намерений»). У каждого ответа есть статус надёжности и дата проверки. Если подходящей
карточки нет, бот честно отказывает и сохраняет вопрос.

**Статус:** не для продакшена. Готовится закрытый тест с 5-10 студентами.
Полный обзор проекта (идея, цели, прогресс, плюсы и минусы, план):
[docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md).

## Как это работает

```
Вопрос -> гибридный поиск по примерам вопросов (E5 + BM25, RRF) -> 8 карточек-кандидатов
       -> Gemini возвращает только JSON {decision, intent_ids}
       -> текст ответа берётся из карточки дословно (+ статус и дата)
```

LLM никогда не пишет текст ответа, она только выбирает id карточки. Поэтому бот не может
придумать факт. Без LLM работает упрощённый селектор `top1` (лучшая карточка по порогу).

Текущий каталог: 68 карточек (38 по permesso, 30 по стипендии), 484 примера реальных вопросов.

## Результаты (маленькие выборки)

| Набор | Размер | LLM-селектор |
| --- | ---: | --- |
| dev (видели при разработке, оптимистично) | 87 | 72.4% верных решений |
| held-out с эталоном | 37 | 29 верно, 1 неверный ответ, 5 лишних отказов |
| fresh, вопросы 2026 (разметка Claude, не проверена владельцем) | 80 | 86% верных решений, 9% неверных ответов, содержательный ответ ~19% |

Подробнее и с оговорками: [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md#5-прогресс).

## Установка (Windows, CMD)

Нужен Python 3.10+.

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[test,retrieval,rag,bot]"
copy .env.example .env
```

Ключи (`GEMINI_API_KEY`, `TELEGRAM_BOT_TOKEN`) указывайте только в локальном `.env`.
Этот файл в `.gitignore` и никогда не коммитится.

## Запуск

Консольное демо карточек:

```bat
python -X utf8 -m messina_info.cli cards-demo --selector top1
python -X utf8 -m messina_info.cli cards-demo --selector llm
```

Telegram-бот на карточках:

```bat
set BOT_MODE=cards
set MESSINA_INTENTS_PATH=data\intents_permesso_v1.jsonl;data\intents_scholarship_v1.jsonl
set MESSINA_ALLOWED_USERS=123456789,987654321
messina-info-bot --selector llm
```

Основные настройки:

| Переменная | Что делает |
| --- | --- |
| `BOT_MODE` | `cards` (бот на карточках) или `channel` (старый RAG по каналу) |
| `MESSINA_INTENTS_PATH` | один или несколько каталогов JSONL; на Windows через `;` |
| `MESSINA_INTENT_SELECTOR` | `top1` или `llm` по умолчанию |
| `MESSINA_ALLOWED_USERS` | id пользователей Telegram через запятую; пусто = доступ у всех |
| `MESSINA_INTENT_MIN_SCORE`, `MESSINA_INTENT_MIN_MARGIN` | пороги для `top1` |

Бот пишет вопросы и выбранные карточки в `data/answers.jsonl`, а вопросы без ответа в
`data/unanswered.jsonl`, без id пользователей. Поля карточки `checked_at` и `valid_until`
(YYYY-MM-DD) показывают дату проверки; после `valid_until` бот предупреждает об устаревании.

## Оценка качества

```bat
python scripts\eval_intents.py
python scripts\eval_intents.py --gold-only
python -u scripts\eval_intents.py --live-llm --limit 20 --max-rps 0.2
python -X utf8 -u scripts\make_fresh_eval.py --live-llm --max-rps 0.2
```

Без `--live-llm` скрипты не обращаются к Gemini. Неудачные вызовы API не засчитываются как
решения; если их больше 5%, прогон помечается `INVALID RUN`. Оценочные наборы не используются
для построения индекса, примеров или промптов, и пороги на них не подбираются.

## Тесты

```bat
python -m pytest -q
```

Все тесты офлайн: фейковые эмбеддинги и фейковая LLM, без сети и загрузки моделей.
Тесту `test_topic_discovery` сейчас нужен установленный `scikit-learn`.

## Структура

- `src/messina_info/` пакет: `intents.py`, `intent_retrieval.py`, `intent_demo.py`,
  `telegram_bot.py`, `cli.py`, `llm.py` и старый RAG по каналу.
- `scripts/` анализ вопросов группы, извлечение веток, карта тем, оценка.
- `eval/` синтетические и обезличенные наборы для проверок.
- `tests/` офлайн-тесты.
- `data/` (не в git) экспорты, каталоги карточек, наборы оценки, кэши.

## Данные и приватность

В репозитории нет сырых экспортов Telegram, сообщений участников, каталогов карточек, баз
данных, кэшей моделей и ключей. Всё это хранится локально в `data/` и закрыто `.gitignore`.
Экспорты анонимизируются, прежде чем ими с кем-то делиться.

## Старый пайплайн

Документация по первому варианту (RAG по каналу с генерацией ответа, реранкер, оценка
маршрутизации, conversation controller) перенесена в [docs/LEGACY_RAG.md](docs/LEGACY_RAG.md).
