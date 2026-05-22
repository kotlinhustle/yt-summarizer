import asyncio
import aiohttp
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

async def get_groq_completion(messages: list, model: str = "llama-3.3-70b-versatile") -> str:
    """Helper for single Groq API call with retry logic."""
    if not GROQ_API_KEY:
        return "Error: GROQ_API_KEY not found in environment."

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.5
    }

    async with aiohttp.ClientSession() as session:
        for attempt in range(4):
            try:
                async with session.post(GROQ_URL, headers=headers, json=payload) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data['choices'][0]['message']['content']
                    elif response.status == 429:
                        # Progressive delay: 12, 24, 36 seconds
                        wait_time = (attempt + 1) * 12
                        print(f"DEBUG: Rate limit hit (429). Attempt {attempt + 1}/4. Waiting {wait_time}s...")
                        if attempt < 3:
                            await asyncio.sleep(wait_time)
                            continue
                        else:
                            return f"Error from Groq API: 429 - Rate Limit Exceeded after 4 attempts."
                    else:
                        error_text = await response.text()
                        return f"Error from Groq API: {response.status} - {error_text}"
            except Exception as e:
                print(f"DEBUG: Exception during Groq call: {e}. Attempt {attempt + 1}/4.")
                if attempt < 3:
                    await asyncio.sleep(5)
                    continue
                return f"Exception during Groq API call: {e}"

def split_text_into_chunks(text: str, chunk_size: int = 1500) -> list:
    """Splits text into smaller chunks to stay well within TPM limits."""
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

async def get_summarization(transcript: str) -> str:
    """
    Summarizes long transcript using small chunks and defensive rate limiting.
    """
    chunks = split_text_into_chunks(transcript, chunk_size=1500)
    
    if len(chunks) == 1:
        # Single request logic
        prompt = (
            "Изучи текст субтитров этого YouTube-видео. Сделай структурированный таймлайн "
            "(главные мысли со ссылкой на примерное время в формате [Минуты:Секунды]) "
            "и краткий итоговый вывод из 3-5 предложений. Пиши строго на русском языке, емко и по делу."
        )
        return await get_groq_completion([
            {"role": "system", "content": "You are a helpful assistant that summarizes YouTube videos concisely in Russian."},
            {"role": "user", "content": f"{prompt}\n\nТекст субтитров:\n{transcript}"}
        ])

    # Multiple chunks processing
    partial_summaries = []
    for i, chunk in enumerate(chunks):
        print(f"DEBUG: Processing chunk {i+1}/{len(chunks)}...")
        messages = [
            {"role": "system", "content": "Сделай краткую выжимку этой части транскрипта YouTube видео на русском языке. Сохрани важные мысли и таймкоды, если они есть."},
            {"role": "user", "content": chunk}
        ]
        summary = await get_groq_completion(messages)
        if "Error from Groq API" in summary or "Exception during Groq" in summary:
            return summary
            
        partial_summaries.append(summary)
        
        # Base defensive delay between successful chunks
        if i < len(chunks) - 1:
            await asyncio.sleep(7)

    # Final aggregation
    combined_summary = "\n\n".join(partial_summaries)
    final_prompt = (
        "Ниже приведены краткие выжимки разных частей одного YouTube-видео. "
        "На основе этого текста сделай единый структурированный таймлайн "
        "(главные мысли со ссылкой на время в формате [Минуты:Секунды]) "
        "и краткий итоговый вывод из 3-5 предложений. Пиши строго на русском языке, емко и по делу."
    )
    
    return await get_groq_completion([
        {"role": "system", "content": "You are a senior analyst summarizing a long video based on partial reports."},
        {"role": "user", "content": f"{final_prompt}\n\nВыжимки частей:\n{combined_summary}"}
    ])
