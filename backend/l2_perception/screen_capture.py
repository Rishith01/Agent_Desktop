from __future__ import annotations

import asyncio
import base64
import io
import time
from dataclasses import dataclass, field
from typing import Protocol

from PIL import Image

from backend.l2_perception.geometry import (
    Rect,
    ScreenGeometry,
    ensure_dpi_awareness,
    primary_scale,
)

THUMB_WIDTH = 256


class CaptureBackend(Protocol):
    def geometry(self) -> ScreenGeometry: ...

    def grab(self) -> Image.Image: ...


class MssBackend:
    def __init__(self) -> None:
        ensure_dpi_awareness()

    def geometry(self) -> ScreenGeometry:
        import mss


        with mss.MSS() as sct:
            monitor = _primary(sct.monitors)
        return ScreenGeometry(
            width=monitor["width"],
            height=monitor["height"],
            left=monitor["left"],
            top=monitor["top"],
            scale=primary_scale(),
        )

    def grab(self) -> Image.Image:
        import mss

        with mss.MSS() as sct:
            shot = sct.grab(_primary(sct.monitors))
        return Image.frombytes("RGB", (shot.width, shot.height), shot.bgra, "raw", "BGRX")


def _primary(monitors: list[dict[str, int]]) -> dict[str, int]:
    for monitor in monitors[1:]:
        if monitor["left"] == 0 and monitor["top"] == 0:
            return monitor
    return monitors[1] if len(monitors) > 1 else monitors[0]


def dhash(image: Image.Image, size: int = 8) -> int:
    small = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = small.load()
    assert px is not None
    bits = 0
    for y in range(size):
        for x in range(size):
            bits = (bits << 1) | (1 if px[x, y] > px[x + 1, y] else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def thumbnail(image: Image.Image, width: int = THUMB_WIDTH) -> Image.Image:
    height = max(1, round(image.height * width / max(image.width, 1)))
    return image.convert("L").resize((width, height), Image.Resampling.BILINEAR)


def changed_pixels(a: Image.Image, b: Image.Image, threshold: int = 16) -> int:
    if a.size != b.size:
        return a.width * a.height
    data_a = a.convert("L").tobytes()
    data_b = b.convert("L").tobytes()
    return sum(1 for x, y in zip(data_a, data_b, strict=True) if abs(x - y) > threshold)


def changed_fraction(a: Image.Image, b: Image.Image, threshold: int = 16) -> float:
    if a.size != b.size:
        return 1.0
    total = a.width * a.height
    return changed_pixels(a, b, threshold) / total if total else 0.0


@dataclass(frozen=True)
class Frame:
    image: Image.Image
    geometry: ScreenGeometry
    captured_at: float = field(default_factory=time.monotonic)

    def dhash(self) -> int:
        return dhash(self.image)

    def thumbnail(self, width: int = THUMB_WIDTH) -> Image.Image:
        return thumbnail(self.image, width)

    def crop(self, rect: Rect) -> Image.Image:
        g = self.geometry
        local = rect.intersect(g.bounds)
        box = (local.left - g.left, local.top - g.top, local.right - g.left, local.bottom - g.top)
        return self.image.crop(box)

    def to_png(self, max_side: int | None = None) -> bytes:
        image = self.image
        if max_side is not None and max(image.size) > max_side:
            ratio = max_side / max(image.size)
            size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
            image = image.resize(size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format="PNG", optimize=False)
        return buf.getvalue()

    def to_data_url(self, max_side: int | None = 1280) -> str:
        return "data:image/png;base64," + base64.b64encode(self.to_png(max_side)).decode("ascii")


class ScreenCapture:
    def __init__(self, backend: CaptureBackend | None = None) -> None:
        self._backend = backend if backend is not None else MssBackend()

    def geometry(self) -> ScreenGeometry:
        return self._backend.geometry()

    def grab(self) -> Frame:
        geometry = self._backend.geometry()
        image = self._backend.grab()
        if image.size != (geometry.width, geometry.height):
            geometry = ScreenGeometry(
                width=image.width,
                height=image.height,
                left=geometry.left,
                top=geometry.top,
                scale=geometry.scale,
            )
        return Frame(image=image.convert("RGB"), geometry=geometry)

    async def agrab(self) -> Frame:
        return await asyncio.to_thread(self.grab)

    async def ageometry(self) -> ScreenGeometry:
        return await asyncio.to_thread(self.geometry)
