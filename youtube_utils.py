import asyncio
import os
import re
from pathlib import Path

import yt_dlp
from groq import Groq


DOWNLOADS_DIR = Path("downloads")
GROQ_STT_MODEL = "whisper-large-v3"


class AudioDownloadError(Exception):
    """Raised when yt-dlp cannot download or convert the audio."""


class TranscriptionError(Exception):
    """Raised when Groq Whisper cannot transcribe the audio."""


def extract_video_id(url: str) -> str:
    """
    Extracts video ID from various YouTube URL formats.
    """
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"be\/([0-9A-Za-z_-]{11}).*",
        r"shorts\/([0-9A-Za-z_-]{11}).*",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def format_time(seconds: float) -> str:
    """Formats seconds into [MM:SS] or [HH:MM:SS] format."""
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60

    if hours:
        return f"[{hours:02d}:{minutes:02d}:{seconds:02d}]"
    return f"[{minutes:02d}:{seconds:02d}]"


def download_audio(url: str) -> Path:
    """
    Downloads the video's audio track and converts it to low-bitrate mp3.
    """
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "format": "bestaudio/best",
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "64",
        }],
        "outtmpl": str(DOWNLOADS_DIR / "%(id)s.%(ext)s"),
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            audio_path = DOWNLOADS_DIR / f"{info['id']}.mp3"
    except Exception as e:
        raise AudioDownloadError(f"Could not download audio: {e}") from e

    if not audio_path.exists():
        raise AudioDownloadError(f"Downloaded mp3 file was not found: {audio_path}")

    return audio_path


def transcribe_audio(audio_path: Path) -> dict:
    """
    Sends mp3 audio to Groq Whisper and returns verbose JSON with segments.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise TranscriptionError("GROQ_API_KEY not found in environment variables!")

    client = Groq(api_key=api_key)

    try:
        with audio_path.open("rb") as audio_file:
            return client.audio.transcriptions.create(
                file=(audio_path.name, audio_file.read()),
                model=GROQ_STT_MODEL,
                response_format="verbose_json",
            )
    except Exception as e:
        raise TranscriptionError(f"Could not transcribe audio: {e}") from e


def build_transcript_from_segments(transcription) -> str:
    """
    Converts Groq Whisper verbose JSON segments into timestamped transcript text.
    """
    segments = getattr(transcription, "segments", None)
    if segments is None and isinstance(transcription, dict):
        segments = transcription.get("segments")

    if not segments:
        text = getattr(transcription, "text", None)
        if text is None and isinstance(transcription, dict):
            text = transcription.get("text")
        if text:
            return f"[00:00] {text.strip()}"
        raise TranscriptionError("Groq transcription response has no text or segments.")

    lines = []
    for segment in segments:
        start = getattr(segment, "start", None)
        text = getattr(segment, "text", None)
        if isinstance(segment, dict):
            start = segment.get("start", start)
            text = segment.get("text", text)

        if start is None or not text:
            continue

        lines.append(f"{format_time(float(start))} {text.strip()}")

    if not lines:
        raise TranscriptionError("Groq transcription segments were empty.")

    return "\n".join(lines)


async def get_transcript_from_audio(url: str) -> str:
    """
    Downloads YouTube audio, transcribes it with Groq Whisper, and removes mp3.
    """
    audio_path = None
    try:
        audio_path = await asyncio.to_thread(download_audio, url)
        transcription = await asyncio.to_thread(transcribe_audio, audio_path)
        return build_transcript_from_segments(transcription)
    finally:
        if audio_path and audio_path.exists():
            try:
                audio_path.unlink()
            except OSError as e:
                print(f"Could not remove temporary audio file {audio_path}: {e}")
