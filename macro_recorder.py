from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from backend.l2_perception.geometry import ScreenGeometry
    from backend.l2_perception.uia_tree import UIElement
    from backend.l4_memory.skill_store import Skill, SkillStore

logger = logging.getLogger(__name__)

MODIFIERS = frozenset({"ctrl", "alt", "shift", "win"})
COMMAND_MODIFIERS = frozenset({"ctrl", "alt", "win"})
IGNORED_COMBOS = (frozenset({"ctrl", "alt", "esc"}),)

ElementResolver = Callable[[int, int], Awaitable["UIElement | None"]]


class SecretInRecordingError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class RawEvent:
    kind: Literal["click", "key"]
    x: int = 0
    y: int = 0
    button: str = "left"
    key: str | None = None
    char: str | None = None
    modifiers: frozenset[str] = frozenset()
    at: float = field(default_factory=time.monotonic)


class InputSource(Protocol):
    def start(self, emit: Callable[[RawEvent], None]) -> None: ...

    def stop(self) -> None: ...


class PynputSource:
    def __init__(self) -> None:
        self._mouse: Any = None
        self._keyboard: Any = None
        self._held: set[str] = set()

    def start(self, emit: Callable[[RawEvent], None]) -> None:
        from pynput import keyboard, mouse

        def name_of(key: Any) -> tuple[str | None, str | None]:
            if isinstance(key, keyboard.KeyCode):
                vk = getattr(key, "vk", None)
                if self._held & COMMAND_MODIFIERS and vk is not None and 0x30 <= vk <= 0x5A:
                    return chr(vk).lower(), None
                return None, key.char
            raw = key.name
            for mod in ("ctrl", "alt", "shift"):
                if raw.startswith(mod):
                    return mod, None
            if raw.startswith("cmd"):
                return "win", None
            return {"escape": "esc", "delete": "del", "page_up": "pageup"}.get(raw, raw), None

        def on_click(x: int, y: int, button: Any, pressed: bool) -> None:
            if pressed:
                emit(RawEvent(kind="click", x=int(x), y=int(y), button=button.name))

        def on_press(key: Any) -> None:
            special, char = name_of(key)
            if special in MODIFIERS:
                self._held.add(special)
                return
            emit(RawEvent(kind="key", key=special, char=char, modifiers=frozenset(self._held)))

        def on_release(key: Any) -> None:
            special, _ = name_of(key)
            if special in MODIFIERS:
                self._held.discard(special)

        self._mouse = mouse.Listener(on_click=on_click)
        self._keyboard = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._mouse.start()
        self._keyboard.start()

    def stop(self) -> None:
        for listener in (self._mouse, self._keyboard):
            if listener is not None:
                listener.stop()
        self._mouse = self._keyboard = None
        self._held.clear()


class MacroRecorder:
    def __init__(
        self,
        *,
        geometry: Callable[[], ScreenGeometry],
        resolver: ElementResolver | None = None,
        source: InputSource | None = None,
        double_click_s: float = 0.4,
        stop_combo: frozenset[str] = frozenset({"ctrl", "alt", "r"}),
    ) -> None:
        self._geometry = geometry
        self._resolver = resolver
        self._source = source
        self._double_click_s = double_click_s
        self._queue: asyncio.Queue[RawEvent | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._steps: list[dict[str, Any]] = []
        self._buffer: list[str] = []
        self._focus_is_password = False
        self._typed_secret = False
        self._last_click: tuple[dict[str, Any], float] | None = None
        self._stop_combo = stop_combo
        self._stop_requested = asyncio.Event()

    @property
    def recording(self) -> bool:
        return self._worker is not None

    @property
    def steps(self) -> list[dict[str, Any]]:
        return [dict(s) for s in self._steps]

    @property
    def contains_secret(self) -> bool:
        return self._typed_secret

    async def start(self) -> None:
        if self._worker is not None:
            raise RuntimeError("already recording")
        self._steps.clear()
        self._buffer.clear()
        self._typed_secret = False
        self._focus_is_password = False
        self._last_click = None
        self._queue = asyncio.Queue()
        self._stop_requested = asyncio.Event()
        loop = asyncio.get_running_loop()
        self._worker = loop.create_task(self._consume(), name="macro-recorder")
        if self._source is not None:
            self._source.start(
                lambda event: loop.call_soon_threadsafe(self._queue.put_nowait, event)
            )

    async def wait_stop_requested(self) -> None:
        await self._stop_requested.wait()

    def feed(self, event: RawEvent) -> None:
        self._queue.put_nowait(event)

    async def stop(self) -> list[dict[str, Any]]:
        if self._worker is None:
            return self.steps
        if self._source is not None:
            self._source.stop()
        self._queue.put_nowait(None)
        worker, self._worker = self._worker, None
        with contextlib.suppress(asyncio.CancelledError):
            await worker
        self._flush()
        return self.steps

    async def save(self, goal: str, store: SkillStore) -> Skill | None:
        if self.recording:
            await self.stop()
        if self._typed_secret:
            raise SecretInRecordingError(
                "the recording typed into a password field; it will not be saved as a skill"
            )
        return await store.learn(goal, self._steps, source="recorded")

    async def _consume(self) -> None:
        while (event := await self._queue.get()) is not None:
            try:
                if event.kind == "click":
                    await self._on_click(event)
                else:
                    self._on_key(event)
            except Exception:
                logger.exception("failed to record %s event", event.kind)

    async def _on_click(self, event: RawEvent) -> None:
        self._flush()
        element = await self._resolver(event.x, event.y) if self._resolver else None
        self._focus_is_password = bool(element and element.is_password)
        args: dict[str, Any]
        if element is not None and element.name.strip():
            args = {"target": element.name.strip(), "control_type": element.control_type}
        else:
            nx, ny = self._geometry().to_norm(event.x, event.y)
            args = {"x": nx, "y": ny}
        if event.button != "left":
            args["button"] = event.button
        last = self._last_click
        if (
            last is not None
            and last[0] == args
            and event.at - last[1] <= self._double_click_s
            and self._steps
            and self._steps[-1]["tool"] == "desktop_click"
        ):
            self._steps[-1]["arguments"]["double"] = True
            self._last_click = None
            return
        self._steps.append({"tool": "desktop_click", "arguments": dict(args)})
        self._last_click = (args, event.at)

    def _on_key(self, event: RawEvent) -> None:
        self._last_click = None
        command = event.modifiers & COMMAND_MODIFIERS
        if event.key is None and event.char is not None and not command:
            if self._focus_is_password:
                self._typed_secret = True
                self._buffer.append("*")
            else:
                self._buffer.append(event.char)
            return
        key = event.key or (event.char or "").lower()
        if not key:
            return
        if key == "backspace" and self._buffer and not command:
            self._buffer.pop()
            return
        if key == "enter" and self._buffer and not command:
            self._flush(press_enter=True)
            return
        self._flush()
        mods = [m for m in ("ctrl", "alt", "shift", "win") if m in event.modifiers]
        combo = [*mods, key]
        if frozenset(combo) == self._stop_combo:
            self._stop_requested.set()
            return
        if frozenset(combo) in IGNORED_COMBOS:
            return
        self._steps.append({"tool": "desktop_hotkey", "arguments": {"keys": combo}})

    def _flush(self, *, press_enter: bool = False) -> None:
        if not self._buffer:
            return
        text = "".join(self._buffer)
        self._buffer.clear()
        args: dict[str, Any] = {"text": text}
        if press_enter:
            args["press_enter"] = True
        self._steps.append({"tool": "desktop_type", "arguments": args})
