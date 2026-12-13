from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from backend.l1_io.audio import FRAME_SAMPLES, FRAME_SECONDS, SAMPLE_RATE, to_float


class VoiceActivity(Protocol):
    def probability(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class SileroVAD:
    CONTEXT = 64

    def __init__(self, model_path: str | Path, *, threads: int = 1) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT), dtype=np.float32)

    def probability(self, frame: np.ndarray) -> float:
        if frame.shape[-1] != FRAME_SAMPLES:
            raise ValueError(f"Silero expects {FRAME_SAMPLES}-sample frames at 16 kHz")
        x = to_float(frame).reshape(1, -1)
        x = np.concatenate([self._context, x], axis=1)
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[:, -self.CONTEXT :]
        return float(out[0][0])


class EnergyVAD:
    def __init__(self, *, threshold_db: float = -38.0, slope_db: float = 3.0) -> None:
        self.threshold_db = threshold_db
        self.slope_db = slope_db

    def reset(self) -> None:
        return None

    def probability(self, frame: np.ndarray) -> float:
        x = to_float(frame)
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        db = 20 * math.log10(max(rms, 1e-9))
        return 1.0 / (1.0 + math.exp(-(db - self.threshold_db) / self.slope_db))


@dataclass(frozen=True)
class Utterance:
    audio: np.ndarray
    speech_s: float
    ended_at_frame: int

    @property
    def duration_s(self) -> float:
        return len(self.audio) / SAMPLE_RATE


class Segmenter:
    def __init__(
        self,
        *,
        start_threshold: float = 0.5,
        end_threshold: float = 0.35,
        min_speech_s: float = 0.1,
        silence_s: float = 0.45,
        preroll_s: float = 0.3,
        max_s: float = 30.0,
    ) -> None:
        self.start_threshold = start_threshold
        self.end_threshold = end_threshold
        self.min_speech_frames = max(1, round(min_speech_s / FRAME_SECONDS))
        self.silence_frames = max(1, round(silence_s / FRAME_SECONDS))
        self.max_frames = max(1, round(max_s / FRAME_SECONDS))
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, round(preroll_s / FRAME_SECONDS)))
        self.reset()

    def reset(self) -> None:
        self._preroll.clear()
        self._frames: list[np.ndarray] = []
        self._voiced_run = 0
        self._silent_run = 0
        self._speech_frames = 0
        self._count = 0
        self.in_speech = False

    def prime(self, frames: list[np.ndarray]) -> None:
        self.reset()
        self._frames = list(frames)
        self._speech_frames = len(frames)
        self.in_speech = True

    def push(self, frame: np.ndarray, probability: float) -> Utterance | None:
        self._count += 1
        if not self.in_speech:
            self._preroll.append(frame)
            self._voiced_run = self._voiced_run + 1 if probability >= self.start_threshold else 0
            if self._voiced_run >= self.min_speech_frames:
                self.in_speech = True
                self._frames = list(self._preroll)
                self._speech_frames = self._voiced_run
                self._silent_run = 0
            return None

        self._frames.append(frame)
        if probability < self.end_threshold:
            self._silent_run += 1
        else:
            self._silent_run = 0
            self._speech_frames += 1
        if self._silent_run >= self.silence_frames or len(self._frames) >= self.max_frames:
            keep = len(self._frames) - max(0, self._silent_run - 2)
            audio = np.concatenate(self._frames[:keep])
            utterance = Utterance(
                audio=audio,
                speech_s=self._speech_frames * FRAME_SECONDS,
                ended_at_frame=self._count,
            )
            self.reset()
            return utterance
        return None
