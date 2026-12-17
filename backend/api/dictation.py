from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
LEVEL_INTERVAL_S = 0.05
MIN_SPEECH_S = 0.3

Send = Callable[[dict[str, Any]], Awaitable[None]]
SourceFactory = Callable[[], Any]
SttFactory = Callable[[], Awaitable[Any]]


def level_of(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    data = frame.astype(np.float32)
    if np.issubdtype(frame.dtype, np.integer):
        data /= 32768.0
    rms = float(np.sqrt(np.mean(np.square(data))))
    return round(min(1.0, rms * 8.0) ** 0.6, 3)


class MicDictation:
    """Records from the microphone for the app's mic button: live levels, then one transcript."""

    def __init__(
        self,
        *,
        source_factory: SourceFactory,
        stt_factory: SttFactory,
        max_seconds: float = 120.0,
    ) -> None:
        self._source_factory = source_factory
        self._stt_factory = stt_factory
        self.max_seconds = max_seconds
        self._stt: Any = None
        self._stt_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._cancelled = False
        self._send: Send | None = None
        self.state = "idle"

    @property
    def active(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self, send: Send) -> None:
        if self.active:
            await send({"type": "mic", "state": self.state})
            return
        self._send = send
        self._stop = asyncio.Event()
        self._cancelled = False
        self._task = asyncio.get_running_loop().create_task(self._record(), name="mic-dictation")

    async def stop(self) -> None:
        self._stop.set()

    async def cancel(self) -> None:
        self._cancelled = True
        self._stop.set()

    async def wait(self) -> None:
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def close(self) -> None:
        await self.cancel()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        await self.wait()
        closer = getattr(self._stt, "close", None)
        if closer is not None:
            closer()
        cloud = getattr(self._stt, "cloud", None)
        if cloud is not None and hasattr(cloud, "aclose"):
            await cloud.aclose()

    async def warm(self) -> None:
        await self._get_stt()

    async def _get_stt(self) -> Any:
        async with self._stt_lock:
            if self._stt is None:
                self._stt = await self._stt_factory()
            return self._stt

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self._send is None:
            return
        try:
            await self._send(payload)
        except Exception:
            logger.debug("could not send %s", payload.get("type"))

    async def _set(self, state: str, **extra: Any) -> None:
        self.state = state
        await self._emit({"type": "mic", "state": state, **extra})

    async def _record(self) -> None:
        from backend.l1_io.audio import AudioHub

        hub = AudioHub(max_queue=4000)
        frames: list[np.ndarray] = []
        stt_ready = asyncio.get_running_loop().create_task(self._get_stt())
        try:
            source = self._source_factory()
        except Exception as exc:
            stt_ready.cancel()
            await self._set("error", error=f"microphone unavailable: {exc}")
            await self._set("idle")
            return
        mic = asyncio.get_running_loop().create_task(source.run(hub))
        await self._set("recording")
        started = time.monotonic()
        last_level = 0.0
        peak = 0.0

        async def collect() -> None:
            nonlocal last_level, peak
            async for frame in hub.frames():
                frames.append(frame)
                peak = max(peak, level_of(frame))
                now = time.monotonic()
                if now - last_level >= LEVEL_INTERVAL_S:
                    last_level = now
                    await self._emit({"type": "mic_level", "level": peak})
                    peak = 0.0

        collector = asyncio.get_running_loop().create_task(collect())
        stopper = asyncio.get_running_loop().create_task(self._stop.wait())
        try:
            done, _ = await asyncio.wait(
                {collector, stopper, mic},
                timeout=self.max_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if mic in done and mic.exception() is not None:
                raise mic.exception()  # type: ignore[misc]
        except Exception as exc:
            await self._set("error", error=f"microphone failed: {exc}")
            self._cancelled = True
        finally:
            mic.cancel()
            hub.close()
            for task in (mic, collector, stopper):
                if task is not collector:
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

        if self._cancelled:
            stt_ready.cancel()
            await self._set("idle")
            return
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        if len(audio) / SAMPLE_RATE < MIN_SPEECH_S:
            stt_ready.cancel()
            await self._emit({"type": "transcript", "text": ""})
            await self._set("idle")
            return
        await self._set("transcribing", seconds=round(time.monotonic() - started, 1))
        try:
            stt = await stt_ready
            result = await stt.transcribe(audio)
            from backend.l1_io.dictation import clean_transcript

            text = clean_transcript(result.text)
        except Exception as exc:
            logger.exception("dictation transcription failed")
            await self._set("error", error=f"could not transcribe: {exc}")
            await self._set("idle")
            return
        await self._emit({"type": "transcript", "text": text})
        await self._set("idle")
