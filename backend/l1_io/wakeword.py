from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Protocol

import numpy as np

from backend.l1_io.audio import to_int16

logger = logging.getLogger(__name__)

OWW_CHUNK = 1280


class WakeWordDetector(Protocol):
    def process(self, frame: np.ndarray) -> bool: ...

    def reset(self) -> None: ...


def bundled_model(name: str) -> Path:
    import openwakeword

    for path in openwakeword.get_pretrained_model_paths():
        if Path(path).stem.startswith(name):
            return Path(path)
    available = sorted(Path(p).stem for p in openwakeword.get_pretrained_model_paths())
    raise FileNotFoundError(f"no bundled wake word {name!r}; available: {available}")


class OpenWakeWordDetector:
    def __init__(
        self,
        model: str | Path = "hey_jarvis",
        *,
        threshold: float = 0.5,
        refractory_s: float = 1.5,
    ) -> None:
        from openwakeword.model import Model

        path = Path(model) if Path(model).suffix == ".onnx" else bundled_model(str(model))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*CUDAExecutionProvider.*")
            self._model = Model(wakeword_model_paths=[str(path)])
        self._name = next(iter(self._model.models))
        features = self._model.preprocessor
        self._blank_mel = features.melspectrogram_buffer.copy()
        self._blank_features = features.feature_buffer.copy()
        self.threshold = threshold
        self.refractory_s = refractory_s
        self._pending = np.zeros(0, dtype=np.int16)
        self._last_fire = 0.0
        self.last_score = 0.0

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.int16)
        self.last_score = 0.0
        self._model.reset()
        features = self._model.preprocessor
        features.raw_data_buffer.clear()
        features.melspectrogram_buffer = self._blank_mel.copy()
        features.feature_buffer = self._blank_features.copy()
        features.accumulated_samples = 0

    def process(self, frame: np.ndarray) -> bool:
        self._pending = np.concatenate([self._pending, to_int16(frame)])
        fired = False
        while len(self._pending) >= OWW_CHUNK:
            chunk, self._pending = self._pending[:OWW_CHUNK], self._pending[OWW_CHUNK:]
            score = float(self._model.predict(chunk)[self._name])
            self.last_score = score
            now = time.monotonic()
            if score >= self.threshold and now - self._last_fire >= self.refractory_s:
                self._last_fire = now
                fired = True
        if fired:
            self.reset()
        return fired
