from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
SILERO_PACKAGE = ("silero-vad", "6.3", "silero_vad/data/silero_vad.onnx")


@dataclass(frozen=True)
class VoicePaths:
    root: Path

    @property
    def silero(self) -> Path:
        return self.root / "silero_vad.onnx"

    @property
    def kokoro_model(self) -> Path:
        return self.root / "kokoro-v1.0.onnx"

    @property
    def kokoro_voices(self) -> Path:
        return self.root / "voices-v1.0.bin"

    def piper(self, voice: str) -> Path:
        return self.root / "piper" / f"{voice}.onnx"

    @property
    def whisper(self) -> Path:
        return self.root / "whisper"

    def missing(self, *, piper_voice: str | None = None) -> list[Path]:
        needed = [self.silero, self.kokoro_model, self.kokoro_voices]
        if piper_voice:
            needed.append(self.piper(piper_voice))
        return [p for p in needed if not p.exists()]


Progress = Callable[[str, int, int | None], None]


def _download(url: str, dest: Path, progress: Progress | None) -> None:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0) or None
        done = 0
        with tmp.open("wb") as fh:
            for block in response.iter_bytes(1 << 20):
                fh.write(block)
                done += len(block)
                if progress:
                    progress(dest.name, done, total)
    tmp.replace(dest)


def _silero_from_pypi(dest: Path) -> None:
    import httpx

    name, version, member = SILERO_PACKAGE
    meta = httpx.get(f"https://pypi.org/pypi/{name}/{version}/json", timeout=30)
    meta.raise_for_status()
    wheel = next(u for u in meta.json()["urls"] if u["filename"].endswith(".whl"))
    data = httpx.get(wheel["url"], follow_redirects=True, timeout=120)
    data.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(data.content)) as archive:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read(member))


def ensure_models(
    paths: VoicePaths,
    *,
    piper_voice: str | None = "en_US-lessac-medium",
    progress: Progress | None = None,
) -> list[Path]:
    fetched: list[Path] = []
    if not paths.silero.exists():
        _silero_from_pypi(paths.silero)
        fetched.append(paths.silero)
    for target, filename in (
        (paths.kokoro_model, "kokoro-v1.0.onnx"),
        (paths.kokoro_voices, "voices-v1.0.bin"),
    ):
        if not target.exists():
            _download(f"{KOKORO_RELEASE}/{filename}", target, progress)
            fetched.append(target)
    if piper_voice:
        model = paths.piper(piper_voice)
        if not model.exists():
            lang, rest = piper_voice.split("-", 1)
            speaker, quality = rest.rsplit("-", 1)
            family = lang.split("_")[0]
            base = f"{PIPER_BASE}/{family}/{lang}/{speaker}/{quality}/{piper_voice}.onnx"
            _download(base, model, progress)
            _download(base + ".json", model.with_suffix(".onnx.json"), progress)
            fetched.append(model)
    return fetched
