import os
import re
import logging
import subprocess
import math
from groq import Groq
import yt_dlp
from telegram import Update, InputFile
from telegram.ext import ApplicationBuilder, MessageHandler, CommandHandler, ContextTypes, filters

logging.basicConfig(level=logging.INFO)

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

groq_client = Groq(api_key=GROQ_API_KEY)
URL_RE = re.compile(r'https?://\S+')
os.makedirs("downloads", exist_ok=True)

MAX_BYTES = 24 * 1024 * 1024
CHUNK_SECONDS = 600
TELEGRAM_LIMIT = 4000  # stay under Telegram's 4096-char hard limit


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Send me a video, a voice note, or a link (Instagram mostly) "
        "and I'll transcribe it and translate it into Persian."
    )


async def send_text_result(msg, text: str, label: str):
    """
    Sends `text` under a `label` heading (e.g. "Original", "Persian").
    If it fits in one Telegram message, sends it as a message.
    If it's too long, sends it as a .txt file instead - no length limit at all.
    """
    full = f"{label}:\n{text}"

    if len(full) <= TELEGRAM_LIMIT:
        await msg.reply_text(full)
        return

    safe_label = label.lower().replace(" ", "_")
    file_path = f"downloads/{safe_label}_{msg.message_id}.txt"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text)

    try:
        with open(file_path, "rb") as f:
            await msg.reply_document(document=InputFile(f, filename=f"{safe_label}.txt"),
                                      caption=f"{label} (sent as a file - too long for a message)")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


def download_video(url: str) -> str:
    ydl_opts = {
        'outtmpl': 'downloads/%(id)s.%(ext)s',
        'format': 'bestvideo+bestaudio/best',
        'merge_output_format': 'mp4',
        'quiet': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)


def extract_audio(input_path: str) -> str:
    output_path = os.path.splitext(input_path)[0] + "_audio.mp3"
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_path,
            "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k",
            output_path,
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg (extract_audio) failed:\n{result.stderr[-800:]}")
    return output_path


def get_duration(filepath: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrapper=1:nokey=1", filepath],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed:\n{result.stderr[-800:]}")
    return float(result.stdout.strip())


def split_audio(filepath: str) -> list[str]:
    duration = get_duration(filepath)
    num_chunks = math.ceil(duration / CHUNK_SECONDS)
    base, ext = os.path.splitext(filepath)
    chunk_paths = []

    for i in range(num_chunks):
        start = i * CHUNK_SECONDS
        chunk_path = f"{base}_part{i}{ext}"
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", filepath,
                "-ss", str(start), "-t", str(CHUNK_SECONDS),
                "-ac", "1", "-ar", "16000", "-b:a", "64k",
                chunk_path,
            ],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg (split_audio, chunk {i}) failed:\n{result.stderr[-800:]}")
        chunk_paths.append(chunk_path)

    return chunk_paths


def transcribe_file(filepath: str) -> str:
    with open(filepath, "rb") as f:
        result = groq_client.audio.transcriptions.create(
            file=f,
            model="whisper-large-v3",
        )
    return result.text


def transcribe(filepath: str) -> str:
    if os.path.getsize(filepath) <= MAX_BYTES:
        return transcribe_file(filepath)

    chunk_paths = split_audio(filepath)
    try:
        return " ".join(transcribe_file(p) for p in chunk_paths)
    finally:
        for p in chunk_paths:
            if os.path.exists(p):
                os.remove(p)


def translate(text: str) -> str:
    """
    Translates arbitrarily long text into Persian by chunking the INPUT
    so the LLM never has to produce a single giant completion that could
    get cut off or rejected.
    """
    CHARS_PER_CHUNK = 6000
    if len(text) <= CHARS_PER_CHUNK:
        return _translate_chunk(text)

    chunks = _split_text_into_chunks(text, CHARS_PER_CHUNK)
    translated_chunks = [_translate_chunk(c) for c in chunks]
    return " ".join(translated_chunks)


def _split_text_into_chunks(text: str, max_len: int) -> list[str]:
    """Splits on sentence boundaries where possible, so chunks don't cut mid-sentence."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= max_len:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def _translate_chunk(text: str) -> str:
    completion = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Translate the following text into Persian (Farsi). Only output the translation, nothing else. No explanations, no notes."},
            {"role": "user", "content": text},
        ],
    )
    return completion.choices[0].message.content


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    filepath = None
    audio_path = None

    try:
        if msg.text:
            match = URL_RE.search(msg.text)
            if match:
                await msg.reply_text("Downloading...")
                filepath = download_video(match.group(0))

        elif msg.video:
            await msg.reply_text("Fetching video...")
            file = await msg.video.get_file()
            filepath = f"downloads/{file.file_id}.mp4"
            await file.download_to_drive(filepath)

        elif msg.voice or msg.audio:
            await msg.reply_text("Fetching audio...")
            media = msg.voice or msg.audio
            file = await media.get_file()
            filepath = f"downloads/{file.file_id}.ogg"
            await file.download_to_drive(filepath)

        if not filepath:
            await msg.reply_text("Send a video/voice file, or a link to one.")
            return

        await msg.reply_text("Extracting audio...")
        audio_path = extract_audio(filepath)

        if os.path.getsize(audio_path) > MAX_BYTES:
            await msg.reply_text("Long file detected, splitting into chunks...")

        await msg.reply_text("Transcribing...")
        text = transcribe(audio_path)

        await msg.reply_text("Translating...")
        translated = translate(text)

        await send_text_result(msg, text, "📝 Original")
        await send_text_result(msg, translated, "🌐 Persian")

    except Exception as e:
        await msg.reply_text(f"Error: {e}")
    finally:
        for p in (filepath, audio_path):
            if p and os.path.exists(p):
                os.remove(p)


app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
app.add_handler(CommandHandler("start", start))
app.add_handler(MessageHandler(
    (filters.TEXT | filters.VIDEO | filters.VOICE | filters.AUDIO) & ~filters.COMMAND,
    handle_message
))
app.run_polling()
