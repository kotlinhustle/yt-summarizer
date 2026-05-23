import asyncio
import re
import uuid
from pathlib import Path

import yt_dlp
from faster_whisper import WhisperModel


DOWNLOADS_DIR = Path("downloads")
WHISPER_MODEL = WhisperModel("small", device="cpu", compute_type="int8")


class AudioDownloadError(Exception):
    """Raised when yt-dlp cannot download or convert the audio."""


class TranscriptionError(Exception):
    """Raised when local Whisper cannot transcribe the audio."""


def extract_video_id(url: str) -> str | None:
    """Extracts video ID from various YouTube URL formats."""
    patterns = [
        r"(?:v=|/)([0-9A-Za-z_-]{11}).*",
        r"be/([0-9A-Za-z_-]{11}).*",
        r"shorts/([0-9A-Za-z_-]{11}).*",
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


def download_audio(url: str, run_id: str) -> Path:
    """Downloads the video's audio track and converts it to low-bitrate mp3."""
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    output_template = str(DOWNLOADS_DIR / f"%(id)s-{run_id}.%(ext)s")

    ydl_opts = {
        "format": "worstaudio/worst",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "32",
            }
        ],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_id = info["id"]
            audio_path = DOWNLOADS_DIR / f"{video_id}-{run_id}.mp3"
    except Exception as e:
        raise AudioDownloadError(f"Could not download audio: {e}") from e

    if not audio_path.exists():
        raise AudioDownloadError(f"Downloaded mp3 file was not found: {audio_path}")

    return audio_path


def transcribe_audio(audio_path: Path) -> str:
    """Transcribes audio locally with faster-whisper and returns timestamped text."""
    try:
        segments, info = WHISPER_MODEL.transcribe(
            str(audio_path),
            beam_size=5,
            language="ru",
            vad_filter=True,
        )
        print(f"=== Начинается расшифровка. Всего минут: {info.duration / 60:.2f} ===")

        segments_list = []
        for segment in segments:
            segment_text = segment.text.strip()
            print(f"[{segment.start // 60:02.0f}:{segment.start % 60:02.0f}] -> {segment_text}")
            segments_list.append(segment)

        lines = [
            f"{format_time(segment.start)} {segment.text.strip()}"
            for segment in segments_list
            if segment.text and segment.text.strip()
        ]
    except Exception as e:
        raise TranscriptionError(f"Could not transcribe audio locally: {e}") from e

    if not lines:
        raise TranscriptionError("Local Whisper returned no text segments.")

    return "\n".join(lines)


async def get_transcript_from_audio(url: str) -> str:
    """Downloads YouTube audio, transcribes it locally, and always removes temp files."""
    audio_path: Path | None = None
    run_id = uuid.uuid4().hex
    try:
        audio_path = await asyncio.to_thread(download_audio, url, run_id)
        return await asyncio.to_thread(transcribe_audio, audio_path)
    finally:
        cleanup_patterns = [f"*-{run_id}*"]
        if audio_path:
            cleanup_patterns.append(f"{audio_path.stem}*")

        for pattern in cleanup_patterns:
            for path in DOWNLOADS_DIR.glob(pattern):
                try:
                    path.unlink()
                except OSError as e:
                    print(f"Could not remove temporary audio file {path}: {e}")
