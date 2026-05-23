import asyncio
import html
import logging
import os
import sys

import ollama
from aiogram import Bot, Dispatcher, F, types
from aiogram.enums import ParseMode
from aiogram.filters import Command
from dotenv import load_dotenv

from database import get_cached_summary, init_db, save_summary
from youtube_utils import (
    AudioDownloadError,
    TranscriptionError,
    extract_video_id,
    get_transcript_from_audio,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_FALLBACK_MODEL = "llama3.2:3b"
OLLAMA_NUM_CTX = 2048
OLLAMA_READY_TIMEOUT = 10
TELEGRAM_SAFE_MESSAGE_LIMIT = 3900

if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN not found in environment variables!")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
ollama_client = ollama.AsyncClient()


MAP_SYSTEM_PROMPT = """
Ты технический ассистент-конспектировщик. Твоя задача — извлечь из куска расшифровки МАКСИМУМ конкретных мыслей, фактов, инструкций, тезисов, методик, авторов и книг, которые упоминает спикер.

Категорически запрещено писать общими фразами вроде "спикер обсуждал X", "рассказывается о Y", "в видео говорится". Пиши строго фактами и тезисами:
"Спикер утверждает, что X работает через Y, потому что..."
"Спикер приводит методику Z: сначала..., затем..., результат..."
"Спикер рекомендует книгу/инструмент/правило N для..."

Сохраняй таймкоды в формате [ММ:СС] у каждого извлеченного тезиса. Если в тексте есть спорное утверждение, передавай его как позицию спикера, не сглаживай и не разбавляй водой.
""".strip()

REDUCE_SYSTEM_PROMPT = """
Ты главный редактор, который создает глубокие инженерные конспекты по докладам и интервью. Собери из мини-выжимок финальный, подробный и структурированный конспект на русском языке. Вся вода, вводные слова и дежурные фразы должны быть безжалостно удалены.

Структура ответа должна быть ТОЛЬКО такой:

ГЛАВНАЯ СУТЬ
3-4 плотных предложения: в чем ключевой посыл видео, главная идея, конфликт или практическая ценность.

ПОДРОБНЫЙ КОНСПЕКТ С ТАЙМКОДАМИ
Мясные смысловые блоки с таймкодами. Вместо абстрактных заголовков пиши развернуто: "[05:12] Суть техники X: нужно сделать вот это и вот то, чтобы получить такой-то результат; иначе возникает ловушка Y". Каждый блок должен содержать конкретные утверждения, методики, причинно-следственные связи, примеры и оговорки.

ПРАКТИЧЕСКИЕ ИНСТРУМЕНТЫ И РЕКОМЕНДАЦИИ
Четкий список конкретных действий, упражнений, книг, плагинов, правил, чеклистов или решений, которые прозвучали в видео и которые можно применить.

⚠️ КРИТИЧЕСКОЕ ПРАВИЛО: Проанализируй выжимки всех чанков. Удали любые повторяющиеся таймкоды, мысли и дубли. Объединяй похожие тезисы спикера в один емкий пункт. Текст должен быть монолитным и без самоповторов.

Если итоговый конспект не передает практический смысл и детали видео — задача провалена. Сделай текст максимально плотным по смыслу.
""".strip()


def split_telegram_message(
    text: str,
    max_length: int = TELEGRAM_SAFE_MESSAGE_LIMIT,
) -> list[str]:
    if len(text) <= max_length:
        return [text]

    parts = []
    remaining = text
    while len(remaining) > max_length:
        split_at = remaining.rfind("\n\n", 0, max_length)
        if split_at == -1:
            split_at = remaining.rfind("\n", 0, max_length)
        if split_at == -1:
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at < max_length // 2:
            split_at = max_length

        parts.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()

    if remaining:
        parts.append(remaining)

    return parts


async def send_long_message(message: types.Message, text: str) -> None:
    for part in split_telegram_message(text):
        await message.answer(part)


def split_text_into_chunks(text: str, max_words: int = 1200) -> list[str]:
    words = text.split()
    return [
        " ".join(words[i : i + max_words])
        for i in range(0, len(words), max_words)
    ]


def extract_ollama_content(response) -> str:
    try:
        return response["message"]["content"].strip()
    except (KeyError, TypeError):
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)
        if content:
            return content.strip()
    raise RuntimeError("Ollama returned an unexpected response format.")


async def stream_ollama_response(
    messages: list[dict[str, str]],
    log_label: str,
    model: str,
) -> str:
    print(f"\n=== Логи инференса {log_label} ({model}) ===")
    content_parts = []

    try:
        stream = await ollama_client.chat(
            model=model,
            messages=messages,
            stream=True,
            options={
                "temperature": 0.25,
                "num_ctx": OLLAMA_NUM_CTX,
            },
        )
        async for part in stream:
            token = part["message"]["content"]
            sys.stdout.write(token)
            sys.stdout.flush()
            content_parts.append(token)
    finally:
        print(f"\n=== Конец {log_label} ({model}) ===")

    content = "".join(content_parts).strip()
    if not content:
        raise RuntimeError("Ollama returned an empty response.")
    return content


async def call_ollama(messages: list[dict[str, str]], log_label: str) -> str:
    try:
        return await stream_ollama_response(messages, log_label, OLLAMA_MODEL)
    except Exception as primary_error:
        print(f"\n=== {OLLAMA_MODEL} failed: {primary_error} ===")
        print(f"=== Falling back to {OLLAMA_FALLBACK_MODEL} ===")
        try:
            return await stream_ollama_response(
                messages,
                f"{log_label} fallback",
                OLLAMA_FALLBACK_MODEL,
            )
        except Exception as fallback_error:
            raise RuntimeError(
                f"Ollama request failed on both models. Primary {OLLAMA_MODEL!r}: "
                f"{primary_error}. Fallback {OLLAMA_FALLBACK_MODEL!r}: {fallback_error}"
            ) from fallback_error


async def ensure_ollama_ready() -> None:
    try:
        await asyncio.wait_for(ollama_client.list(), timeout=OLLAMA_READY_TIMEOUT)
    except Exception as e:
        raise RuntimeError(
            "Ollama is not available. Start Ollama and make sure the model is pulled: "
            f"ollama pull {OLLAMA_MODEL}"
        ) from e


async def summarize_text(transcript: str, status_msg: types.Message | None = None) -> str:
    chunks = split_text_into_chunks(transcript, max_words=800)
    if not chunks:
        raise ValueError("Transcript is empty.")

    partial_summaries = []
    for index, chunk in enumerate(chunks, start=1):
        logger.info("Summarizing transcript chunk %s/%s", index, len(chunks))
        if status_msg:
            await status_msg.edit_text(
                f"Речь распознана. Ollama обрабатывает чанк {index}/{len(chunks)}..."
            )
        messages = [
            {
                "role": "system",
                "content": MAP_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    "Сделай компактную мини-выжимку этой части расшифровки. "
                    "Не растягивай ответ, оставь только хардкорные факты, тезисы, "
                    "методики и рекомендации с таймкодами.\n\n"
                    f"{chunk}"
                ),
            },
        ]
        partial_summaries.append(await call_ollama(messages, f"чанка {index}/{len(chunks)}"))

    if status_msg:
        await status_msg.edit_text("Склеиваю финальный конспект через Ollama...")

    combined_summaries = "\n\n".join(
        f"Часть {index}:\n{summary}"
        for index, summary in enumerate(partial_summaries, start=1)
    )
    final_messages = [
        {
            "role": "system",
            "content": REDUCE_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                "Ниже мини-выжимки частей одного видео. Собери из них единый "
                "структурированный конспект на русском языке с таймкодами [ММ:СС].\n\n"
                f"{combined_summaries}"
            ),
        },
    ]

    return await call_ollama(final_messages, "финального Reduce")


@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    await message.answer(
        "Привет! Я локальный бот для суммаризации YouTube-видео.\n\n"
        "Отправь ссылку на видео YouTube, youtu.be или shorts, а я скачаю аудио, "
        "распознаю речь локально через Whisper и соберу конспект через Ollama.",
    )


@dp.message(F.text.contains("youtu"))
async def handle_youtube_link(message: types.Message):
    url = message.text.strip()
    video_id = extract_video_id(url)

    if not video_id:
        await message.answer("Не удалось распознать ссылку на YouTube-видео.")
        return

    cached = await get_cached_summary(video_id)
    if cached:
        _title, summary, _cached_url = cached
        await send_long_message(message, f"Результат из кэша:\n\n{summary}\n\n{url}")
        return

    status_msg = await message.answer(
        "Скачиваю аудио, распознаю речь локально и анализирую видео. "
        "Это может занять время."
    )

    try:
        transcript = await get_transcript_from_audio(url)
    except AudioDownloadError as e:
        logger.exception("Audio download failed")
        await status_msg.edit_text(
            "Не удалось скачать аудио из видео:\n"
            f"<code>{html.escape(str(e))}</code>",
            parse_mode=ParseMode.HTML,
        )
        return
    except TranscriptionError as e:
        logger.exception("Audio transcription failed")
        await status_msg.edit_text(
            "Не удалось распознать речь локальным Whisper:\n"
            f"<code>{html.escape(str(e))}</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    if not transcript:
        await status_msg.edit_text("Не удалось получить текст из аудио.")
        return

    logger.info("Transcription finished. Transcript length: %s characters", len(transcript))
    await status_msg.edit_text("Речь распознана. Передаю текст в Ollama...")

    try:
        summary = await summarize_text(transcript, status_msg=status_msg)
    except Exception as e:
        logger.exception("Local AI summarization failed")
        await status_msg.edit_text(
            f"Ошибка локальной суммаризации:\n<code>{html.escape(str(e))}</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    await save_summary(video_id, "YouTube Video", summary, url)

    await status_msg.delete()
    await send_long_message(message, f"Готово!\n\n{summary}\n\n{url}")


async def main():
    await init_db()
    await ensure_ollama_ready()

    logger.info("Starting bot...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Bot stopped.")
