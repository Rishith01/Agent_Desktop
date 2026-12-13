from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE


def to_float(samples: np.ndarray) -> np.ndarray:
    if samples.dtype == np.int16:
        return samples.astype(np.float32) / 32768.0
    return samples.astype(np.float32, copy=False)


def to_int16(samples: np.ndarray) -> np.ndarray:
    if samples.dtype == np.int16:
        return samples
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(src_rate, dst_rate)
    out = resample_poly(to_float(samples), dst_rate // g, src_rate // g)
    return out.astype(np.float32)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1).astype(np.float32), int(rate)


def write_wav(path: str | Path, samples: np.ndarray, rate: int) -> None:
    import soundfile as sf

    sf.write(str(path), to_float(samples), rate, subtype="PCM_16")


def frames_of(samples: np.ndarray) -> list[np.ndarray]:
    pcm = to_int16(samples)
    pad = (-len(pcm)) % FRAME_SAMPLES
    if pad:
        pcm = np.concatenate([pcm, np.zeros(pad, dtype=np.int16)])
    return [pcm[i : i + FRAME_SAMPLES] for i in range(0, len(pcm), FRAME_SAMPLES)]


class AudioHub:
    def __init__(self, *, preroll_s: float = 0.5, max_queue: int = 400) -> None:
        self._subscribers: list[asyncio.Queue[np.ndarray | None]] = []
        self._ring: deque[np.ndarray] = deque(maxlen=max(1, round(preroll_s / FRAME_SECONDS)))
        self._max_queue = max_queue
        self.frames_seen = 0

    def publish(self, frame: np.ndarray) -> None:
        self.frames_seen += 1
        self._ring.append(frame)
        for queue in list(self._subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(frame)

    def preroll(self) -> list[np.ndarray]:
        return list(self._ring)

    def close(self) -> None:
        for queue in list(self._subscribers):
            queue.put_nowait(None)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=self._max_queue)
        self._subscribers.append(queue)
        try:
            while (frame := await queue.get()) is not None:
                yield frame
        finally:
            self._subscribers.remove(queue)


class FrameSource(Protocol):
    async def run(self, hub: AudioHub) -> None: ...


class WavSource:
    def __init__(self, samples: np.ndarray, rate: int, *, realtime: bool = True) -> None:
        self.frames = frames_of(resample(samples, rate, SAMPLE_RATE))
        self.realtime = realtime
        self.emitted_at: list[float] = []

    @classmethod
    def from_file(cls, path: str | Path, *, realtime: bool = True) -> WavSource:
        samples, rate = read_wav(path)
        return cls(samples, rate, realtime=realtime)

    async def run(self, hub: AudioHub) -> None:
        start = time.perf_counter()
        for index, frame in enumerate(self.frames):
            if self.realtime:
                due = start + (index + 1) * FRAME_SECONDS
                await asyncio.sleep(max(0.0, due - time.perf_counter()))
            else:
                await asyncio.sleep(0)
            self.emitted_at.append(time.perf_counter())
            hub.publish(frame)
        hub.close()


class MicrophoneSource:
    def __init__(self, *, device: int | str | None = None) -> None:
        self.device = device

    async def run(self, hub: AudioHub) -> None:
        import sounddevice as sd

        loop = asyncio.get_running_loop()

        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            if status:
                logger.debug("microphone status: %s", status)
            frame = np.frombuffer(bytes(indata), dtype=np.int16).copy()
            loop.call_soon_threadsafe(hub.publish, frame)

        stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            channels=1,
            dtype="int16",
            device=self.device,
            callback=callback,
        )
        with stream:
            try:
                await asyncio.Event().wait()
            finally:
                hub.close()


class AudioSink(Protocol):
    @property
    def playing(self) -> bool: ...

    async def write(self, samples: np.ndarray, rate: int) -> None: ...

    def flush(self) -> int: ...

    async def drain(self) -> None: ...


class _Buffer:
    def __init__(self, on_empty: Any = None) -> None:
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._lock = threading.Lock()
        self._on_empty = on_empty

    def push(self, samples: np.ndarray) -> None:
        with self._lock:
            self._chunks.append(samples)

    def pull(self, count: int) -> np.ndarray:
        out = np.zeros(count, dtype=np.float32)
        filled = 0
        with self._lock:
            while filled < count and self._chunks:
                head = self._chunks[0]
                take = min(count - filled, len(head) - self._offset)
                out[filled : filled + take] = head[self._offset : self._offset + take]
                filled += take
                self._offset += take
                if self._offset >= len(head):
                    self._chunks.popleft()
                    self._offset = 0
            emptied = filled > 0 and not self._chunks
        if emptied and self._on_empty is not None:
            self._on_empty()
        return out

    def clear(self) -> int:
        with self._lock:
            dropped = sum(len(c) for c in self._chunks) - self._offset
            self._chunks.clear()
            self._offset = 0
        return max(0, dropped)

    @property
    def pending(self) -> int:
        with self._lock:
            return sum(len(c) for c in self._chunks) - self._offset


class SoundDeviceSink:
    def __init__(self, *, rate: int = 24_000, device: int | str | None = None) -> None:
        self.rate = rate
        self.device = device
        self._buffer = _Buffer(on_empty=self._signal_idle)
        self._stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._idle = asyncio.Event()
        self._idle.set()

    def _signal_idle(self) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._idle.set)

    @property
    def playing(self) -> bool:
        return self._buffer.pending > 0

    def _ensure_stream(self) -> None:
        if self._stream is not None:
            return
        import sounddevice as sd

        def callback(outdata: Any, frames: int, time_info: Any, status: Any) -> None:
            outdata[:, 0] = self._buffer.pull(frames)

        self._stream = sd.OutputStream(
            samplerate=self.rate,
            channels=1,
            dtype="float32",
            blocksize=480,
            latency="low",
            device=self.device,
            callback=callback,
        )
        self._stream.start()

    async def write(self, samples: np.ndarray, rate: int) -> None:
        self._loop = asyncio.get_running_loop()
        self._ensure_stream()
        data = resample(to_float(samples), rate, self.rate)
        if data.size:
            self._idle.clear()
            self._buffer.push(data)

    def flush(self) -> int:
        dropped = self._buffer.clear()
        self._idle.set()
        return dropped

    async def drain(self) -> None:
        await self._idle.wait()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class MemorySink:
    def __init__(self, *, rate: int = 24_000, realtime: bool = True) -> None:
        self.rate = rate
        self.realtime = realtime
        self.chunks: list[tuple[float, np.ndarray]] = []
        self.flushes: list[tuple[float, int]] = []
        self._play_until = 0.0
        self._idle = asyncio.Event()
        self._idle.set()
        self._timer: asyncio.TimerHandle | None = None

    @property
    def playing(self) -> bool:
        return time.perf_counter() < self._play_until

    @property
    def first_audio_at(self) -> float | None:
        return self.chunks[0][0] if self.chunks else None

    async def write(self, samples: np.ndarray, rate: int) -> None:
        now = time.perf_counter()
        data = resample(to_float(samples), rate, self.rate)
        self.chunks.append((now, data))
        if self.realtime and data.size:
            self._play_until = max(self._play_until, now) + len(data) / self.rate
            self._idle.clear()
            if self._timer is not None:
                self._timer.cancel()
            self._timer = asyncio.get_running_loop().call_later(
                self._play_until - now, self._idle.set
            )

    def flush(self) -> int:
        now = time.perf_counter()
        dropped = max(0, round((self._play_until - now) * self.rate))
        self._play_until = now
        self.flushes.append((now, dropped))
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._idle.set()
        return dropped

    async def drain(self) -> None:
        await self._idle.wait()
