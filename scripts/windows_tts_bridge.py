"""Serve the installed Microsoft Desktop speech voices to OpenMAIC over loopback."""

import io
import logging
import math
import re
import threading
import wave
from contextlib import asynccontextmanager, contextmanager
from typing import Literal

import pythoncom
import pywintypes
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from win32com.client import Dispatch

PORT = 8890
SAPI_PCM_24KHZ_16BIT_MONO = 26
SAPI_SPEAK_PLAIN_TEXT = 16
TOKEN_ROOT = r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens"
VOICE_TOKENS = {
    "huihui": "TTS_MS_ZH-CN_HUIHUI_11.0",
    "zira": "TTS_MS_EN-US_ZIRA_11.0",
}
HAN_TEXT = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
SENTENCE_BREAK = re.compile(r"(?<=[。！？!?])\s*|(?<=\.)\s+|[\r\n]+")
SYNTHESIS_LOCK = threading.Lock()
LOG = logging.getLogger("uvicorn.error")


class SpeechRequest(BaseModel):
    model: Literal["windows-sapi", "kokoro-v1"] = "windows-sapi"
    input: str = Field(min_length=1, max_length=8000)
    voice: str = Field(default="auto", min_length=1, max_length=64)
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    response_format: Literal["wav"] = "wav"


@contextmanager
def com_apartment():
    # FastAPI dispatches synchronous endpoints to worker threads.
    pythoncom.CoInitializeEx(pythoncom.COINIT_APARTMENTTHREADED)
    try:
        yield
    finally:
        pythoncom.CoUninitialize()


def voice_token(voice_id):
    token = Dispatch("SAPI.SpObjectToken")
    token.SetId(f"{TOKEN_ROOT}\\{VOICE_TOKENS[voice_id]}", "", False)
    return token


def check_installed_voices():
    with com_apartment():
        for voice_id in VOICE_TOKENS:
            description = voice_token(voice_id).GetDescription()
            LOG.info("Windows TTS voice %s: %s", voice_id, description)


def speech_chunks(text, requested_voice):
    if requested_voice in VOICE_TOKENS:
        return [(requested_voice, text)]

    # The stock Lemonade catalogue can also send Kokoro voice IDs. For those
    # IDs, or "auto", choose the installed voice by the sentence's script.
    chunks = []
    for sentence in SENTENCE_BREAK.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        voice_id = "huihui" if HAN_TEXT.search(sentence) else "zira"
        if chunks and chunks[-1][0] == voice_id:
            chunks[-1][1].append(sentence)
        else:
            chunks.append((voice_id, [sentence]))
    return [(voice_id, " ".join(sentences)) for voice_id, sentences in chunks]


def synthesize_pcm(chunks, speed):
    voice = Dispatch("SAPI.SpVoice")
    stream = Dispatch("SAPI.SpMemoryStream")
    audio_format = stream.Format
    audio_format.Type = SAPI_PCM_24KHZ_16BIT_MONO
    stream.Format = audio_format
    voice.Rate = max(-10, min(10, round(math.log2(speed) * 10)))
    voice.AudioOutputStream = stream

    for voice_id, text in chunks:
        voice.Voice = voice_token(voice_id)
        voice.Speak(text, SAPI_SPEAK_PLAIN_TEXT)

    if stream.Format.Type != SAPI_PCM_24KHZ_16BIT_MONO:
        raise RuntimeError("SAPI did not honor the requested PCM format")
    return bytes(stream.GetData())


def synthesize_wav(text, voice_id, speed):
    chunks = speech_chunks(text, voice_id)
    with SYNTHESIS_LOCK, com_apartment():
        samples = synthesize_pcm(chunks, speed)

    if not samples:
        raise RuntimeError("SAPI produced no samples")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(samples)
    return output.getvalue()


@asynccontextmanager
async def lifespan(_app):
    await run_in_threadpool(check_installed_voices)
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
def health():
    return {"status": "ok", "service": "openmaic-sapi-tts"}


@app.post("/v1/audio/speech")
def speech(request: SpeechRequest):
    text = request.input.strip()
    if not text or "\x00" in text:
        raise HTTPException(status_code=422, detail="Input must be nonempty text without NULs.")
    try:
        data = synthesize_wav(text, request.voice, request.speed)
    except (pywintypes.com_error, RuntimeError):
        LOG.exception("Windows SAPI synthesis failed")
        raise HTTPException(status_code=503, detail="Windows speech synthesis failed.") from None
    return Response(content=data, media_type="audio/wav")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT)
