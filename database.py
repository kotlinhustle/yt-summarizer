import aiosqlite
import os

DB_PATH = "history.db"

async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS history (
                video_id TEXT PRIMARY KEY,
                title TEXT,
                summary TEXT,
                url TEXT
            )
        """)
        await db.commit()

async def get_cached_summary(video_id: str):
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT title, summary, url FROM history WHERE video_id = ?", 
            (video_id,)
        ) as cursor:
            return await cursor.fetchone()

async def save_summary(video_id: str, title: str, summary: str, url: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR REPLACE INTO history (video_id, title, summary, url) VALUES (?, ?, ?, ?)",
            (video_id, title, summary, url)
        )
        await db.commit()
