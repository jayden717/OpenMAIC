"""Serve the locally installed official CosyVoice3 FP32 model over loopback."""

import asyncio
import io
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[1]
PORT = 8891
SERVICE = "openmaic-cosyvoice-tts"
MODEL_ID = "Fun-CosyVoice3-0.5B-2512"
VOICE_ID = "classroom-natural"
SAMPLE_RATE = 24000
NATURAL_CLASSROOM = "请用普通话，像老师在教室里和学生自然交谈。语气平和，音调起伏小一些，重点词稍加重音。"
INSTRUCTION = f"You are a helpful assistant. {NATURAL_CLASSROOM}<|endofprompt|>"
LOG = logging.getLogger("uvicorn.error")


class SpeechRequest(BaseModel):
    model: Literal["Fun-CosyVoice3-0.5B-2512"] = MODEL_ID
    input: str = Field(min_length=1, max_length=8000)
    voice: Literal["classroom-natural"] = VOICE_ID
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    response_format: Literal["wav"] = "wav"


def level_speech(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Gently lift quiet speech without raising the original peak."""
    peak = float(np.max(np.abs(samples)))
    if peak == 0:
        return samples
    if peak > 0.999:
        samples = samples * np.float32(0.999 / peak)
        peak = float(np.max(np.abs(samples)))

    frame_size = max(1, sample_rate // 50)
    starts = np.arange(0, len(samples), frame_size)
    frames = np.pad(samples, (0, (-len(samples)) % frame_size)).reshape(-1, frame_size)
    counts = np.minimum(frame_size, len(samples) - starts)
    energy = np.sum(frames**2, axis=1) / counts
    smooth_energy = np.convolve(np.pad(energy, (2, 2), mode="edge"), np.full(5, 0.2), mode="valid")
    level_db = 10 * np.log10(np.maximum(energy, 1e-12))
    smooth_db = 10 * np.log10(np.maximum(smooth_energy, 1e-12))

    # The raw frame gates pauses while the smoothed level prevents syllable-to-syllable pumping.
    activity = np.clip((level_db + 44) / 12, 0, 1)
    activity = activity**2 * (3 - 2 * activity)
    boost_db = np.clip((-20 - smooth_db) * 0.85, 0, 6) * activity
    frame_peaks = np.max(np.abs(frames), axis=1)
    previous = np.r_[frame_peaks[0], frame_peaks[:-1]]
    following = np.r_[frame_peaks[1:], frame_peaks[-1]]
    nearby_peaks = np.maximum.reduce([previous, frame_peaks, following])
    frame_gain = np.minimum(10 ** (boost_db / 20), peak / np.maximum(nearby_peaks, 1e-12))
    frame_gain = np.maximum(frame_gain, 1)
    gain = np.interp(np.arange(len(samples)), starts + frame_size / 2, frame_gain).astype(samples.dtype)
    return samples * gain


class SpeechEngine:
    def __init__(self, runtime_dir: Path):
        source = runtime_dir / "source"
        model_dir = runtime_dir / "model"
        dependency_dirs = (
            runtime_dir / "py314-transformers4",
            runtime_dir / "py314-deps",
            source,
            source / "third_party" / "Matcha-TTS",
        )
        for path in dependency_dirs:
            if not path.is_dir():
                raise RuntimeError(f"Missing CosyVoice runtime directory: {path}")
        self.reference = source / "asset" / "zero_shot_prompt.wav"
        if not self.reference.is_file() or not (model_dir / "cosyvoice3.yaml").is_file():
            raise RuntimeError(f"Missing the official CosyVoice model configuration or reference in {runtime_dir}")

        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path[:0] = [str(path) for path in dependency_dirs]

        import soundfile
        import torch
        from torchaudio.transforms import Resample
        from transformers import Qwen2ForCausalLM, __version__ as transformers_version

        from cosyvoice.cli import frontend
        from cosyvoice.cli.cosyvoice import AutoModel
        from cosyvoice.llm.llm import Qwen2Encoder
        from cosyvoice.utils.common import set_all_random_seed

        if transformers_version != "4.51.3":
            raise RuntimeError(f"CosyVoice requires Transformers 4.51.3, found {transformers_version}")
        if not torch.cuda.is_available():
            raise RuntimeError("CosyVoice requires a CUDA GPU")

        def load_reference(path, target_rate, min_sr=16000):
            audio, sample_rate = soundfile.read(path, always_2d=True, dtype="float32")
            audio = torch.from_numpy(audio).transpose(0, 1).mean(dim=0, keepdim=True)
            if sample_rate == target_rate:
                return audio
            if sample_rate < min_sr:
                raise ValueError(f"Reference sample rate must be at least {min_sr} Hz")
            return Resample(orig_freq=sample_rate, new_freq=target_rate)(audio)

        def initialize_qwen_float32(encoder, pretrain_path):
            torch.nn.Module.__init__(encoder)
            encoder.model = Qwen2ForCausalLM.from_pretrained(
                pretrain_path, torch_dtype=torch.float32, local_files_only=True
            )

        # The upstream INFO logger prints synthesis text. The bridge logs service events separately.
        logging.getLogger().setLevel(logging.WARNING)
        frontend.load_wav = load_reference
        original_init = Qwen2Encoder.__init__
        Qwen2Encoder.__init__ = initialize_qwen_float32
        try:
            self.model = AutoModel(model_dir=str(model_dir), fp16=False)
        finally:
            Qwen2Encoder.__init__ = original_init

        core = self.model.model
        for module in (core.llm, core.flow, core.hift):
            placement = {(parameter.device.type, parameter.dtype) for parameter in module.parameters()}
            if placement != {("cuda", torch.float32)}:
                raise RuntimeError(f"CosyVoice {type(module).__name__} did not load as CUDA FP32")
        if core.fp16 or self.model.sample_rate != SAMPLE_RATE:
            raise RuntimeError("CosyVoice did not load with the expected precision and sample rate")
        if core.llm.llm.model.config._attn_implementation != "sdpa":
            raise RuntimeError("CosyVoice requires the validated Qwen2 SDPA backend")

        # CosyVoice decodes speech with its own projection. Requesting Qwen's
        # vocabulary logits and every intermediate hidden state wastes work
        # for each generated speech token. Keep the same input mask and KV cache.
        decoder = core.llm.llm.model.model

        def decode_step(xs, masks, cache=None):
            output = decoder(
                inputs_embeds=xs,
                attention_mask=masks[:, -1, :],
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                output_hidden_states=False,
            )
            return output.last_hidden_state, output.past_key_values

        core.llm.llm.forward_one_step = decode_step

        # The bridge accepts only this fixed voice. Cache the prompt features
        # once instead of paging the ONNX models back in for every text chunk.
        self.model.add_zero_shot_spk(INSTRUCTION, str(self.reference), VOICE_ID)
        self.model.frontend.speech_tokenizer_session = None
        self.model.frontend.campplus_session = None

        original_llm_job = core.llm_job

        def capture_llm_failure(*args):
            try:
                original_llm_job(*args)
            except Exception as error:
                # A failed upstream worker does not raise in its joining thread.
                self.llm_failure = type(error).__name__

        core.llm_job = capture_llm_failure
        self.llm_failure = None
        self.torch = torch
        self.soundfile = soundfile
        self.set_seed = set_all_random_seed
        LOG.info("CosyVoice loaded on %s in FP32", torch.cuda.get_device_name())

    def synthesize(self, text: str, speed: float) -> bytes:
        self.set_seed(173)
        self.llm_failure = None
        chunks = []
        for chunk in self.model.inference_instruct2(
            text, INSTRUCTION, str(self.reference), zero_shot_spk_id=VOICE_ID, stream=False, speed=speed
        ):
            if self.llm_failure:
                raise RuntimeError(f"CosyVoice language-model worker failed ({self.llm_failure})")
            chunks.append(chunk["tts_speech"].detach().cpu())
        if self.llm_failure or not chunks:
            raise RuntimeError("CosyVoice did not produce complete audio")

        samples = self.torch.cat(chunks, dim=-1).squeeze(0).float().numpy()
        if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
            raise RuntimeError("CosyVoice produced invalid mono audio")
        if np.max(np.abs(samples)) < 1e-3:
            raise RuntimeError("CosyVoice produced effectively silent audio")
        output = io.BytesIO()
        self.soundfile.write(output, level_speech(samples, SAMPLE_RATE), SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return output.getvalue()


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime_dir = ROOT / os.environ.get("OPENMAIC_COSYVOICE_RUNTIME_DIR", "logs/cosyvoice-trial")
    app.state.engine = await run_in_threadpool(SpeechEngine, runtime_dir.resolve())
    app.state.synthesis_lock = asyncio.Lock()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
def health():
    return {"status": "ok", "service": SERVICE, "model": MODEL_ID, "voice": VOICE_ID}


@app.post("/v1/audio/speech")
async def speech(body: SpeechRequest, request: Request):
    text = body.input.strip()
    if not text or "\x00" in text:
        raise HTTPException(status_code=422, detail="Input must be nonempty text without NULs.")
    queued = time.monotonic()
    async with request.app.state.synthesis_lock:
        if await request.is_disconnected():
            return Response(status_code=499)
        started = time.monotonic()
        try:
            audio = await run_in_threadpool(request.app.state.engine.synthesize, text, body.speed)
        except Exception as error:
            LOG.error("CosyVoice synthesis failed (%s)", type(error).__name__)
            raise HTTPException(status_code=503, detail="CosyVoice speech synthesis failed.") from None
        LOG.info(
            "Speech ready: chars=%d queue=%.2fs synthesis=%.2fs",
            len(text), started - queued, time.monotonic() - started,
        )
    return Response(content=audio, media_type="audio/wav")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, workers=1)
