from __future__ import annotations

import logging
import sys
from dataclasses import dataclass

logger = logging.getLogger(__name__)

NORM_MAX = 1000


@dataclass(frozen=True, slots=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def is_empty(self) -> bool:
        return self.width == 0 or self.height == 0

    @property
    def center(self) -> tuple[int, int]:
        return self.left + self.width // 2, self.top + self.height // 2

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def intersect(self, other: Rect) -> Rect:
        left, top = max(self.left, other.left), max(self.top, other.top)
        right, bottom = min(self.right, other.right), min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return Rect(left, top, left, top)
        return Rect(left, top, right, bottom)

    def expand(self, pad: int) -> Rect:
        return Rect(self.left - pad, self.top - pad, self.right + pad, self.bottom + pad)

    @classmethod
    def around(cls, x: int, y: int, radius: int) -> Rect:
        return cls(x - radius, y - radius, x + radius + 1, y + radius + 1)


@dataclass(frozen=True, slots=True)
class ScreenGeometry:
    width: int
    height: int
    left: int = 0
    top: int = 0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError("screen size must be positive")
        if self.scale <= 0:
            raise ValueError("scale must be positive")

    @property
    def bounds(self) -> Rect:
        return Rect(self.left, self.top, self.left + self.width, self.top + self.height)

    @property
    def logical_size(self) -> tuple[int, int]:
        return round(self.width / self.scale), round(self.height / self.scale)

    def clamp(self, x: int, y: int) -> tuple[int, int]:
        cx = min(max(x, self.left), self.left + self.width - 1)
        cy = min(max(y, self.top), self.top + self.height - 1)
        return cx, cy

    def to_norm(self, x: int, y: int) -> tuple[int, int]:
        cx, cy = self.clamp(x, y)
        return (
            _scale_down(cx - self.left, self.width),
            _scale_down(cy - self.top, self.height),
        )

    def from_norm(self, nx: float, ny: float) -> tuple[int, int]:
        return (
            self.left + _scale_up(nx, self.width),
            self.top + _scale_up(ny, self.height),
        )

    def rect_to_norm(self, rect: Rect) -> tuple[int, int, int, int]:
        x1, y1 = self.to_norm(rect.left, rect.top)
        x2, y2 = self.to_norm(rect.right - 1, rect.bottom - 1)
        return x1, y1, x2, y2

    def norm_to_rect(self, x1: float, y1: float, x2: float, y2: float) -> Rect:
        left, top = self.from_norm(min(x1, x2), min(y1, y2))
        right, bottom = self.from_norm(max(x1, x2), max(y1, y2))
        return Rect(left, top, right + 1, bottom + 1)

    def logical_to_physical(self, x: float, y: float) -> tuple[int, int]:
        return round(x * self.scale), round(y * self.scale)

    def physical_to_logical(self, x: float, y: float) -> tuple[int, int]:
        return round(x / self.scale), round(y / self.scale)

    def logical_rect_to_physical(self, rect: Rect) -> Rect:
        left, top = self.logical_to_physical(rect.left, rect.top)
        right, bottom = self.logical_to_physical(rect.right, rect.bottom)
        return Rect(left, top, right, bottom)


def _scale_down(offset: int, size: int) -> int:
    return 0 if size <= 1 else round(offset * NORM_MAX / (size - 1))


def _scale_up(value: float, size: int) -> int:
    clamped = min(max(float(value), 0.0), float(NORM_MAX))
    return round(clamped * (size - 1) / NORM_MAX)


_DPI_AWARENESS: str | None = None


def ensure_dpi_awareness() -> str:
    global _DPI_AWARENESS
    if _DPI_AWARENESS is not None:
        return _DPI_AWARENESS
    if sys.platform != "win32":
        _DPI_AWARENESS = "not-windows"
        return _DPI_AWARENESS
    import ctypes

    user32 = ctypes.windll.user32
    result = "unchanged"
    try:
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            result = "per-monitor-v2"
    except (AttributeError, OSError):
        pass
    if result == "unchanged":
        try:
            if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
                result = "per-monitor"
        except (AttributeError, OSError):
            pass
    if result == "unchanged":
        try:
            if user32.SetProcessDPIAware():
                result = "system"
        except (AttributeError, OSError):
            pass
    _DPI_AWARENESS = result
    logger.info("DPI awareness: %s", result)
    return result


def primary_scale() -> float:
    if sys.platform != "win32":
        return 1.0
    import ctypes
    from ctypes import wintypes

    try:
        monitor = ctypes.windll.user32.MonitorFromPoint(wintypes.POINT(0, 0), 1)
        dpi_x, dpi_y = wintypes.UINT(), wintypes.UINT()
        if (
            ctypes.windll.shcore.GetDpiForMonitor(
                monitor, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y)
            )
            == 0
            and dpi_x.value
        ):
            return dpi_x.value / 96.0
    except (AttributeError, OSError):
        pass
    try:
        dpi = ctypes.windll.user32.GetDpiForSystem()
        if dpi:
            return dpi / 96.0
    except (AttributeError, OSError):
        pass
    return 1.0
