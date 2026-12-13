from __future__ import annotations

import asyncio
import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from backend.l1_io.audio import SAMPLE_RATE, to_float

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    language: str | None = None
    audio_s: float = 0.0
    elapsed_s: float = 0.0
    source: str = "local"


class SpeechToText(Protocol):
    async def transcribe(self, audio: np.ndarray) -> Transcript: ...


class FasterWhisperSTT:
    def __init__(
        self,
        model: str = "base",
        *,
        download_root: str | Path | None = None,
        language: str | None = None,
        compute_type: str = "int8",
        cpu_threads: int = 0,
        beam_size: int = 1,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            model,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            download_root=str(download_root) if download_root else None,
        )
        self.language = language
        self.beam_size = beam_size
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords or None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omnidesk-stt")

    async def transcribe(self, audio: np.ndarray) -> Transcript:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._transcribe_sync, audio)

    def _transcribe_sync(self, audio: np.ndarray) -> Transcript:
        started = time.perf_counter()
        samples = to_float(audio)
        segments, info = self._model.transcribe(
            samples,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=self.initial_prompt,
            hotwords=self.hotwords,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return Transcript(
            text=text,
            language=getattr(info, "language", None),
            audio_s=len(samples) / SAMPLE_RATE,
            elapsed_s=time.perf_counter() - started,
        )

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def warm(stt: Any) -> None:
    if isinstance(stt, FasterWhisperSTT):
        stt._transcribe_sync(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))


GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class CloudSTTError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class GroqSTT:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "whisper-large-v3-turbo",
        language: str | None = None,
        timeout_s: float = 10.0,
        url: str = GROQ_URL,
        transport: Any = None,
    ) -> None:
        import httpx

        self.model = model
        self.language = language
        self.url = url
        self._client = httpx.AsyncClient(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    async def transcribe(self, audio: np.ndarray) -> Transcript:
        import httpx
        import soundfile as sf

        started = time.perf_counter()
        samples = to_float(audio)
        buffer = io.BytesIO()
        sf.write(buffer, samples, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        data = {"model": self.model, "response_format": "json", "temperature": "0"}
        if self.language:
            data["language"] = self.language
        files = {"file": ("speech.flac", buffer.getvalue(), "audio/flac")}
        try:
            response = await self._client.post(self.url, data=data, files=files)
        except httpx.HTTPError as exc:
            raise CloudSTTError(f"network error ({type(exc).__name__})") from None
        if response.status_code != 200:
            raise CloudSTTError(
                f"Groq returned HTTP {response.status_code}", status=response.status_code
            )
        text = str(response.json().get("text", "")).strip()
        return Transcript(
            text=text,
            language=self.language,
            audio_s=len(samples) / SAMPLE_RATE,
            elapsed_s=time.perf_counter() - started,
            source="cloud",
        )

    async def warm(self) -> None:
        try:
            await self._client.get(self.url.rsplit("/audio/", 1)[0] + "/models")
        except Exception as exc:
            logger.info("could not pre-connect to Groq (%s)", type(exc).__name__)

    async def aclose(self) -> None:
        await self._client.aclose()


class HedgedSTT:
    def __init__(
        self,
        cloud: SpeechToText,
        local: SpeechToText,
        *,
        hedge_s: float = 0.5,
        deadline_s: float = 1.5,
        cooldown_s: float = 60.0,
    ) -> None:
        if not 0 <= hedge_s <= deadline_s:
            raise ValueError("need 0 <= hedge_s <= deadline_s")
        self.cloud = cloud
        self.local = local
        self.hedge_s = hedge_s
        self.deadline_s = deadline_s
        self.cooldown_s = cooldown_s
        self._cloud_off_until = 0.0
        self._cloud_disabled = False
        self.last_source = ""

    @property
    def cloud_available(self) -> bool:
        return not self._cloud_disabled and time.monotonic() >= self._cloud_off_until

    async def transcribe(self, audio: np.ndarray) -> Transcript:
        started = time.perf_counter()
        if not self.cloud_available:
            return await self._local(audio, started)
        cloud = asyncio.ensure_future(self.cloud.transcribe(audio))
        try:
            await asyncio.wait({cloud}, timeout=self.hedge_s)
            result = self._cloud_result(cloud)
            if result is not None:
                return self._finish(result, started)
            local = asyncio.ensure_future(self.local.transcribe(audio))
            if not cloud.done():
                remaining = max(0.0, self.deadline_s - (time.perf_counter() - started))
                await asyncio.wait({cloud}, timeout=remaining)
                result = self._cloud_result(cloud)
                if result is not None:
                    local.cancel()
                    return self._finish(result, started)
            return self._finish(await local, started)
        finally:
            if not cloud.done():
                cloud.cancel()
                logger.info("cloud transcription missed the %.1fs deadline", self.deadline_s)

    async def _local(self, audio: np.ndarray, started: float) -> Transcript:
        return self._finish(await self.local.transcribe(audio), started)

    def _cloud_result(self, task: asyncio.Future[Transcript]) -> Transcript | None:
        if not task.done() or task.cancelled():
            return None
        error = task.exception()
        if error is None:
            return task.result()
        status = getattr(error, "status", None)
        if status in (401, 403):
            self._cloud_disabled = True
            logger.warning("cloud transcription disabled: the API key was rejected")
        else:
            self._cloud_off_until = time.monotonic() + self.cooldown_s
            logger.info("cloud transcription unavailable (%s); using local for a while", error)
        return None

    def _finish(self, result: Transcript, started: float) -> Transcript:
        self.last_source = result.source
        return Transcript(
            text=result.text,
            language=result.language,
            audio_s=result.audio_s,
            elapsed_s=time.perf_counter() - started,
            source=result.source,
        )

    def close(self) -> None:
        closer = getattr(self.local, "close", None)
        if closer is not None:
            closer()
