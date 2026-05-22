# YouTube Summarizer Telegram Bot

Интеллектуальный Telegram-бот для суммаризации YouTube-видео с использованием Groq API (Llama 3.3).

## Стек
- **Python 3.9+**
- **aiogram 3.x**: Для работы с Telegram API.
- **youtube-transcript-api**: Для получения субтитров.
- **aiohttp**: Для асинхронных запросов к Groq API.
- **aiosqlite**: Для асинхронной работы с базой данных SQLite.
- **python-dotenv**: Для управления переменными окружения.

## Функционал
- Поддержка ссылок `youtube.com`, `youtu.be` и `shorts`.
- Получение субтитров на русском и английском языках.
- Генерация краткой выжимки и структурированного таймлайна с помощью ИИ.
- Кэширование результатов в локальной БД (SQLite) для экономии токенов и ускорения ответов.

## Установка

1. Клонируйте репозиторий.
2. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```
3. Создайте файл `.env` на основе `.env.example` и заполните его:
   - `BOT_TOKEN`: Получите у [@BotFather](https://t.me/BotFather).
   - `GROQ_API_KEY`: Получите в [Groq Console](https://console.groq.com/).

## Запуск
```bash
python bot.py
```

## Структура проекта
- `bot.py`: Основная логика бота и обработчики.
- `database.py`: Модуль работы с БД (SQLite).
- `youtube_utils.py`: Извлечение ID видео и получение транскриптов.
- `groq_utils.py`: Взаимодействие с Groq API.
- `requirements.txt`: Список библиотек.
