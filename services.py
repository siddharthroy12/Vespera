"""Pipecat services for local Apple-Silicon models: Parakeet TDT 0.6B v3 (STT) and Kokoro-82M (TTS).

Both models are MLX. Each has its own single worker thread (MLX arrays stay on the thread that created
them), so listening never has to wait behind speaking.
"""
import asyncio
import tempfile
import threading
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame, TTSAudioRawFrame
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.time import time_now_iso8601

STT_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parakeet")
TTS_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kokoro")

_PARAKEET = {}


def load_parakeet(model: str = "mlx-community/parakeet-tdt-0.6b-v3"):
    """Load Parakeet once; every call's service shares it."""
    if model not in _PARAKEET:
        from parakeet_mlx import from_pretrained
        m = STT_POOL.submit(from_pretrained, model).result()
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:  # warm up
            sf.write(f.name, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
            STT_POOL.submit(m.transcribe, f.name).result()
        _PARAKEET[model] = m
    return _PARAKEET[model]


class ParakeetSTTService(SegmentedSTTService):
    """Parakeet TDT 0.6B v3 on MLX. Transcribes each VAD-detected speech segment."""

    def __init__(self, *, model: str = "mlx-community/parakeet-tdt-0.6b-v3", **kwargs):
        super().__init__(settings=STTSettings(model=model, language=None), **kwargs)
        self._model = load_parakeet(model)

    @property
    def wants_wav_segments(self) -> bool:  # we want raw 16-bit PCM
        return False

    @property
    def segment_sample_rate(self) -> int:  # Parakeet reads 16 kHz
        return 16000

    def can_generate_metrics(self) -> bool:
        return True

    def _transcribe(self, pcm: np.ndarray) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            sf.write(f.name, pcm, 16000, subtype="PCM_16")
            return self._model.transcribe(f.name).text.strip()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        try:
            await self.start_processing_metrics()
            pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
            text = await asyncio.get_running_loop().run_in_executor(STT_POOL, self._transcribe, pcm)
            await self.stop_processing_metrics()
            if text:
                logger.debug(f"Parakeet: [{text}]")
                yield TranscriptionFrame(text, self._user_id, time_now_iso8601())
        except Exception as e:
            yield ErrorFrame(error=f"Parakeet error: {e}")


_KOKORO = {}


def load_kokoro(model: str = "mlx-community/Kokoro-82M-bf16", voice: str = "af_heart"):
    """Load Kokoro once (and warm it up); every call's service shares it."""
    if model not in _KOKORO:
        from mlx_audio.tts.utils import load_model

        def _load():
            m = load_model(model)
            list(m.generate(text="Hi there, how are you?", voice=voice, lang_code="a"))  # warm up
            return m

        _KOKORO[model] = TTS_POOL.submit(_load).result()
    return _KOKORO[model]


class KokoroMLXTTSService(TTSService):
    """Kokoro-82M on MLX (via mlx-audio). Renders one sentence at a time, far faster than real time."""

    def __init__(self, *, voice: str = "af_heart", speed: float = 1.0, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model="kokoro-82m", voice=voice, language=None),
            **kwargs,
        )
        self._speed = speed
        self._model = load_kokoro(voice=voice)

    def can_generate_metrics(self) -> bool:
        return True

    def _render(self, text: str, voice: str, cancel: threading.Event) -> np.ndarray | None:
        parts = []
        for result in self._model.generate(text=text, voice=voice, speed=self._speed, lang_code="a"):
            if cancel.is_set():
                return None
            parts.append(np.array(result.audio, dtype=np.float32))
        return np.concatenate(parts) if parts else None

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        try:
            if sum(c in "{}();=<>[]\\|" for c in text) > 0.08 * len(text):  # code / symbols: not speakable
                return
            await self.start_tts_usage_metrics(text)
            cancel = threading.Event()
            fut = TTS_POOL.submit(self._render, text, self._settings.voice or "af_heart", cancel)
            try:
                audio = await asyncio.wrap_future(fut)
            except asyncio.CancelledError:
                cancel.set(); fut.cancel()  # user interrupted
                raise
            await self.stop_ttfb_metrics()
            if audio is None:
                return
            sr = self._model.sample_rate
            pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
            step = sr // 5 * 2  # 200 ms chunks
            for i in range(0, len(pcm), step):
                yield TTSAudioRawFrame(audio=pcm[i:i + step], sample_rate=sr, num_channels=1, context_id=context_id)
        except Exception as e:
            yield ErrorFrame(error=f"Kokoro error: {e}")
        finally:
            await self.stop_ttfb_metrics()
