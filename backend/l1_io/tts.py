from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

_SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
_CLAUSE = re.compile(r"(?<=[,;:—])\s+")
_MARKDOWN = re.compile(r"[*_`#>]+|\[([^\]]+)\]\([^)]*\)")


@dataclass(frozen=True, slots=True)
class AudioChunk:
    samples: np.ndarray
    rate: int
    text: str


def clean_for_speech(text: str) -> str:
    text = _MARKDOWN.sub(lambda m: m.group(1) or "", text)
    return " ".join(text.split())


def split_for_speech(text: str, *, first_max: int = 32, max_chars: int = 220) -> list[str]:
    cleaned = clean_for_speech(text)
    if not cleaned:
        return []
    sentences = [s.strip() for s in _SENTENCE.split(cleaned) if s.strip()]
    head, rest = _first_piece(sentences[0], first_max)
    chunks = [head]
    remaining = ([rest] if rest else []) + sentences[1:]
    for sentence in remaining:
        chunks.extend(_bounded(sentence, max_chars))
    return chunks


def _first_piece(sentence: str, first_max: int) -> tuple[str, str]:
    clause = _CLAUSE.search(sentence)
    if clause is not None and clause.start() <= first_max + 16:
        return sentence[: clause.start()].strip(), sentence[clause.end() :].strip()
    if len(sentence) <= first_max:
        return sentence, ""
    cut = sentence.rfind(" ", 0, first_max)
    if cut <= 0:
        return sentence, ""
    return sentence[:cut].strip(), sentence[cut:].strip()


def _bounded(sentence: str, limit: int) -> list[str]:
    if len(sentence) <= limit:
        return [sentence]
    pieces: list[str] = []
    current = ""
    for clause in _CLAUSE.split(sentence):
        if current and len(current) + 1 + len(clause) > limit:
            pieces.append(current)
            current = clause
        else:
            current = f"{current} {clause}".strip()
    if current:
        pieces.append(current)
    out: list[str] = []
    for piece in pieces:
        while len(piece) > limit:
            cut = piece.rfind(" ", 0, limit)
            cut = cut if cut > limit // 3 else limit
            out.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            out.append(piece)
    return out


class TextToSpeech(Protocol):
    def stream(self, text: str) -> AsyncIterator[AudioChunk]: ...


class _ThreadedTTS:
    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omnidesk-tts")

    def _synth(self, text: str) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    async def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        loop = asyncio.get_running_loop()
        for piece in split_for_speech(text):
            samples, rate = await loop.run_in_executor(self._executor, self._synth, piece)
            if samples.size:
                yield AudioChunk(
                    samples=samples.astype(np.float32, copy=False), rate=rate, text=piece
                )

    def warm(self) -> None:
        self._synth("Ready.")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class KokoroTTS(_ThreadedTTS):
    def __init__(
        self,
        model_path: str | Path,
        voices_path: str | Path,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        lang: str = "en-us",
    ) -> None:
        super().__init__()
        from kokoro_onnx import Kokoro

        self._kokoro = Kokoro(str(model_path), str(voices_path))
        if voice not in self._kokoro.get_voices():
            raise ValueError(f"unknown Kokoro voice {voice!r}")
        self.voice = voice
        self.speed = speed
        self.lang = lang

    def _synth(self, text: str) -> tuple[np.ndarray, int]:
        samples, rate = self._kokoro.create(
            text, voice=self.voice, speed=self.speed, lang=self.lang
        )
        return np.asarray(samples, dtype=np.float32), int(rate)


class PiperTTS(_ThreadedTTS):
    def __init__(self, model_path: str | Path) -> None:
        super().__init__()
        from piper import PiperVoice

        self._voice = PiperVoice.load(str(model_path))

    def _synth(self, text: str) -> tuple[np.ndarray, int]:
        parts: list[np.ndarray] = []
        rate = 22_050
        for chunk in self._voice.synthesize(text):
            parts.append(np.asarray(chunk.audio_float_array, dtype=np.float32))
            rate = int(chunk.sample_rate)
        return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)), rate


class FallbackTTS:
    def __init__(self, primary: TextToSpeech, fallback: TextToSpeech) -> None:
        self.primary = primary
        self.fallback = fallback
        self.used_fallback = False

    async def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        delivered = 0
        try:
            async for chunk in self.primary.stream(text):
                delivered += 1
                yield chunk
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if delivered:
                logger.warning("primary TTS failed mid-reply (%s); stopping", type(exc).__name__)
                return
            logger.warning("primary TTS failed (%s); using fallback voice", type(exc).__name__)
        self.used_fallback = True
        async for chunk in self.fallback.stream(text):
            yield chunk
