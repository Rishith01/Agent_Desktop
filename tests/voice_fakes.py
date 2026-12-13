from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import numpy as np

from backend.core.settings import Settings
from backend.l1_io.audio import FRAME_SAMPLES, SAMPLE_RATE
from backend.l1_io.models import VoicePaths
from backend.l1_io.stt import Transcript
from backend.l1_io.tts import AudioChunk


def silence(seconds: float, *, noise: float = 2e-4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(round(seconds * SAMPLE_RATE)) * noise).astype(np.float32)


def speech_like(seconds: float, *, f0: float = 140.0, amplitude: float = 0.25) -> np.ndarray:
    t = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    voice = np.zeros_like(t)
    for harmonic in range(1, 16):
        freq = f0 * harmonic
        formant = np.exp(-(((freq - 700) / 300) ** 2)) + 0.6 * np.exp(-(((freq - 1200) / 400) ** 2))
        voice += (0.15 + formant) / harmonic * np.sin(2 * np.pi * freq * t)
    syllables = 0.55 + 0.45 * np.abs(np.sin(2 * np.pi * 2.0 * t))
    voice *= syllables
    voice /= np.max(np.abs(voice)) or 1.0
    return (voice * amplitude).astype(np.float32)


def frame_aligned(seconds: float) -> float:
    frames = round(seconds * SAMPLE_RATE / FRAME_SAMPLES)
    return frames * FRAME_SAMPLES / SAMPLE_RATE


class FakeSTT:
    def __init__(self, texts: Sequence[str] = (), *, delay_s: float = 0.05) -> None:
        self.texts = list(texts)
        self.delay_s = delay_s
        self.heard: list[float] = []

    async def transcribe(self, audio: np.ndarray) -> Transcript:
        self.heard.append(len(audio) / SAMPLE_RATE)
        await asyncio.sleep(self.delay_s)
        text = self.texts.pop(0) if self.texts else f"utterance {len(self.heard)}"
        return Transcript(text=text, audio_s=len(audio) / SAMPLE_RATE)


class FakeTTS:
    def __init__(self, *, chunk_s: float = 0.5, delay_s: float = 0.05, rate: int = 24_000) -> None:
        self.chunk_s = chunk_s
        self.delay_s = delay_s
        self.rate = rate
        self.spoken: list[str] = []
        self.chunks_out = 0

    async def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        self.spoken.append(text)
        for word in text.split():
            await asyncio.sleep(self.delay_s)
            t = np.arange(round(self.chunk_s * self.rate)) / self.rate
            tone = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            self.chunks_out += 1
            yield AudioChunk(samples=tone, rate=self.rate, text=word)


class FailingTTS:
    def __init__(self, *, after: int = 0) -> None:
        self.after = after

    async def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        for index in range(self.after):
            yield AudioChunk(samples=np.zeros(100, np.float32), rate=24_000, text=f"p{index}")
        raise RuntimeError("voice model crashed")


class FakeWake:
    def __init__(self, fire_on: set[int]) -> None:
        self.fire_on = fire_on
        self.count = 0
        self.resets = 0

    def process(self, frame: np.ndarray) -> bool:
        self.count += 1
        return self.count in self.fire_on

    def reset(self) -> None:
        self.resets += 1


class FakeDucker:
    def __init__(self) -> None:
        self.ducked = False
        self.log: list[str] = []

    async def duck(self) -> None:
        self.ducked = True
        self.log.append("duck")

    async def restore(self) -> None:
        self.ducked = False
        self.log.append("restore")


def real_models() -> VoicePaths | None:
    root = os.environ.get("OMNIDESK_TEST_MODELS")
    paths = VoicePaths(Path(root) if root else Settings(_env_file=None).models_dir)
    needed = (paths.silero, paths.kokoro_model, paths.kokoro_voices)
    return paths if all(p.exists() for p in needed) else None


def whisper_available(paths: VoicePaths, model: str) -> bool:
    if not paths.whisper.exists():
        return False
    return any(f"faster-whisper-{model}" in p.name for p in paths.whisper.iterdir())
