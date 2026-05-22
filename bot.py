import asyncio
import html
import os
import logging
import aiohttp
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.enums import ParseMode

from database import init_db, get_cached_summary, save_summary
from youtube_utils import (
    AudioDownloadError,
    TranscriptionError,
    extract_video_id,
    get_transcript_from_audio,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"
TELEGRAM_SAFE_MESSAGE_LIMIT = 3900

if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN not found in environment variables!")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

def split_telegram_message(text: str, max_length: int = TELEGRAM_SAFE_MESSAGE_LIMIT) -> list[str]:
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
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
    ]

async def call_groq_with_retries(
    messages: list[dict[str, str]],
    max_tokens: int = 1200,
) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not found in environment variables!")

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": max_tokens,
    }

    async with aiohttp.ClientSession() as session:
        for attempt in range(4):
            try:
                async with session.post(GROQ_URL, headers=headers, json=payload) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data["choices"][0]["message"]["content"]

                    error_text = await response.text()

                    if response.status == 429:
                        if attempt == 3:
                            raise RuntimeError(
                                f"Groq API rate limit exceeded after 4 attempts: {error_text}"
                            )

                        wait_time = (attempt + 1) * 15
                        logger.warning(
                            "Groq rate limit hit. Attempt %s/4. Sleeping %s seconds.",
                            attempt + 1,
                            wait_time,
                        )
                        await asyncio.sleep(wait_time)
                        continue

                    if response.status == 413:
                        raise RuntimeError(
                            "Groq API rejected the payload as too large (413)."
                        )

                    raise RuntimeError(f"Groq API error {response.status}: {error_text}")
            except aiohttp.ClientError as e:
                if attempt == 3:
                    raise RuntimeError(f"Groq API network error after 4 attempts: {e}") from e
                await asyncio.sleep(5)

    raise RuntimeError("Groq API request failed after retries.")

async def summarize_text(transcript: str) -> str:
    chunks = split_text_into_chunks(transcript, max_words=1200)
    if not chunks:
        raise ValueError("Transcript is empty.")

    partial_summaries = []
    for index, chunk in enumerate(chunks, start=1):
        logger.info("Summarizing transcript chunk %s/%s", index, len(chunks))
        messages = [
            {
                "role": "system",
                "content": (
                    "Ты технический ассистент-конспектировщик. Твоя задача — извлечь "
                    "из куска субтитров МАКСИМУМ конкретных мыслей, инструкций, "
                    "тезисов, методик, авторов или книг, которые упоминает спикер. "
                    "Категорически запрещено писать общими фразами вроде 'спикер "
                    "обсуждает X' или 'рассказывается о Y'. Пиши строго фактами: "
                    "'Спикер утверждает, что X работает через Y, потому что...', "
                    "'Приводится пример правила Z...'. Обязательно сохраняй точные "
                    "таймкоды для каждого извлеченного тезиса."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Сделай компактную мини-выжимку этой части субтитров. "
                    "Не растягивай ответ, оставь только ключевые тезисы.\n\n"
                    f"{chunk}"
                ),
            },
        ]
        partial_summaries.append(await call_groq_with_retries(messages, max_tokens=900))

        if index < len(chunks):
            await asyncio.sleep(8)

    combined_summaries = "\n\n".join(
        f"Часть {index}:\n{summary}"
        for index, summary in enumerate(partial_summaries, start=1)
    )
    final_messages = [
            {
                "role": "system",
                "content": (
                    "Ты главный редактор, который создаёт глубокие инженерные конспекты "
                    "по докладам. Твоя задача — собрать из полученных мини-выжимок "
                    "финальный, подробный и структурированный конспект на русском языке. "
                    "Вся вода и дежурные фразы должны быть безжалостно удалены.\n\n"
                    "Структура твоего ответа должна быть ТОЛЬКО такой:\n"
                    "ГЛАВНАЯ СУТЬ (3-4 предложения — в чём ключевой посыл видео, "
                    "его главная идея).\n\n"
                    "ПОДРОБНЫЙ КОНСПЕКТ С ТАЙМКОДАМИ (Распиши ключевые смысловые блоки. "
                    "Вместо абстрактных заголовков пиши развернуто, например: "
                    "'[05:12] Суть техники X: нужно делать вот это и вот то, чтобы "
                    "получить такой-то результат, иначе случится ловушка Y').\n\n"
                    "️ПРАКТИЧЕСКИЕ ИНСТРУМЕНТЫ И РЕКОМЕНДАЦИИ (Чёткий список конкретных "
                    "действий, упражнений, книг, плагинов или правил, которые прозвучали "
                    "в видео и которые можно применить в жизни).\n\n"
                    "Если итоговый конспект не передает практический смысл и детали видео "
                    "— задача провалена. Сделай текст максимально плотным по смыслу."
                ),
            },
        {
            "role": "user",
            "content": (
                "Ниже мини-выжимки частей одного видео. Собери из них единый "
                "структурированный таймлайн на русском языке: главные мысли с "
                "примерными таймкодами в формате [ММ:СС], затем краткий итог "
                "из 3-5 предложений.\n\n"
                f"{combined_summaries}"
            ),
        },
    ]

    return await call_groq_with_retries(final_messages, max_tokens=2200)

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    await message.answer(
        "👋 <b>Привет! Я бот для суммаризации YouTube-видео.</b>\n\n"
        "Просто отправь мне ссылку на видео (youtube.com, youtu.be или shorts), "
        "и я сделаю для тебя краткую выжимку и таймлайн.",
        parse_mode=ParseMode.HTML
    )

@dp.message(F.text.contains("youtu"))
async def handle_youtube_link(message: types.Message):
    url = message.text.strip()
    video_id = extract_video_id(url)

    if not video_id:
        await message.answer("❌ Не удалось распознать ссылку на YouTube видео.")
        return

    # 1. Check Cache
    cached = await get_cached_summary(video_id)
    if cached:
        title, summary, cached_url = cached
        await send_long_message(message, f"🎬 Результат (из кэша):\n\n{summary}\n\n🔗 {url}")
        return

    # 2. Inform user and start processing
    status_msg = await message.answer("⏳ Скачиваю аудио, распознаю речь и анализирую видео... Это может занять время.")

    # 3. Download audio and transcribe it
    try:
        transcript = await get_transcript_from_audio(url)
    except AudioDownloadError as e:
        logger.exception("Audio download failed")
        await status_msg.edit_text(f"❌ Не удалось скачать аудио из видео:\n<code>{html.escape(str(e))}</code>", parse_mode=ParseMode.HTML)
        return
    except TranscriptionError as e:
        logger.exception("Audio transcription failed")
        await status_msg.edit_text(f"❌ Не удалось распознать речь через Groq Whisper:\n<code>{html.escape(str(e))}</code>", parse_mode=ParseMode.HTML)
        return

    if not transcript:
        await status_msg.edit_text("❌ Не удалось получить текст из аудио.")
        return

    # 4. Get AI Summarization
    try:
        summary = await summarize_text(transcript)
    except Exception as e:
        logger.exception("AI summarization failed")
        await status_msg.edit_text(f"AI summarization error:\n<code>{html.escape(str(e))}</code>", parse_mode=ParseMode.HTML)
        return
    if summary.startswith("Error"):
        await status_msg.edit_text(f"❌ Произошла ошибка при работе с ИИ:\n<code>{html.escape(summary)}</code>", parse_mode=ParseMode.HTML)
        return

    # 5. Save to Database
    # Note: We don't have the video title easily without another API call or scrapers. 
    # For now, we'll store the ID or a placeholder as title.
    await save_summary(video_id, "YouTube Video", summary, url)

    # 6. Final response
    await status_msg.delete()
    await send_long_message(message, f"✅ Готово!\n\n{summary}\n\n🔗 {url}")

async def main():
    # Initialize database
    await init_db()
    
    # Start polling
    logger.info("Starting bot...")
    await dp.start_polling(bot)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Bot stopped.")
