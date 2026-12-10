from __future__ import annotations

from collections.abc import Callable, Sequence
from types import SimpleNamespace

from PIL import Image, ImageDraw

from backend.l2_perception.geometry import Rect, ScreenGeometry
from backend.l2_perception.uia_tree import UIElement, UISnapshot


class FakeScreen:
    def __init__(self, geometry: ScreenGeometry, color: tuple[int, int, int] = (30, 30, 30)):
        self._geometry = geometry
        self.image = Image.new("RGB", (geometry.width, geometry.height), color)
        self.grabs = 0

    def geometry(self) -> ScreenGeometry:
        return self._geometry

    def grab(self) -> Image.Image:
        self.grabs += 1
        return self.image.copy()

    def paint(self, rect: Rect, color: tuple[int, int, int]) -> None:
        g = self._geometry
        ImageDraw.Draw(self.image).rectangle(
            (
                rect.left - g.left,
                rect.top - g.top,
                rect.right - g.left - 1,
                rect.bottom - g.top - 1,
            ),
            fill=color,
        )


class FakeUIA:
    def __init__(self, elements: Sequence[UIElement] = (), window: str = "App") -> None:
        self.elements = list(elements)
        self.window = window
        self.calls = 0
        self.fail = False

    async def snapshot(self, max_depth: int, max_elements: int) -> UISnapshot:
        self.calls += 1
        if self.fail:
            raise RuntimeError("COM error")
        return UISnapshot(window=self.window, elements=tuple(self.elements[:max_elements]))


def element(
    name: str,
    rect: Rect,
    control_type: str = "ButtonControl",
    *,
    rid: str | None = None,
    **kwargs,
) -> UIElement:
    return UIElement(
        runtime_id=rid or f"id-{name}",
        name=name,
        control_type=control_type,
        rect=rect,
        **kwargs,
    )


class FakeInput:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.on_click: Callable[[int, int], None] | None = None
        self.on_type: Callable[[str], None] | None = None

    def click(self, x: int, y: int, *, button: str, clicks: int) -> None:
        self.events.append(("click", x, y, button, clicks))
        if self.on_click:
            self.on_click(x, y)

    def type_text(self, text: str) -> None:
        if not text.isascii():
            raise ValueError("typing non-ASCII text is not supported yet")
        self.events.append(("type", text))
        if self.on_type:
            self.on_type(text)

    def hotkey(self, keys: Sequence[str]) -> None:
        self.events.append(("hotkey", tuple(keys)))

    def scroll(self, amount: int, x: int, y: int) -> None:
        self.events.append(("scroll", amount, x, y))


class FakeGateway:
    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, list[dict]]] = []

    async def complete(self, role, messages, **kwargs):
        self.calls.append((role, messages))
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return SimpleNamespace(text=text, route="fake-vlm")
