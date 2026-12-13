from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from backend.core.schemas import AgentEvent, EventType, Layer
from backend.l1_io.audio import SAMPLE_RATE, AudioHub
from backend.l1_io.stt import SpeechToText

if TYPE_CHECKING:
    from backend.core.bus import EventBus

logger = logging.getLogger(__name__)

Profile = Literal["code", "chat", "prose"]

CODE_APPS = frozenset(
    {
        "code.exe",
        "cursor.exe",
        "devenv.exe",
        "pycharm64.exe",
        "idea64.exe",
        "windowsterminal.exe",
        "wt.exe",
        "cmd.exe",
        "powershell.exe",
        "pwsh.exe",
        "notepad++.exe",
        "sublime_text.exe",
    }
)
CHAT_APPS = frozenset(
    {
        "slack.exe",
        "discord.exe",
        "whatsapp.exe",
        "teams.exe",
        "ms-teams.exe",
        "telegram.exe",
        "signal.exe",
    }
)

_FILLER = re.compile(
    r"(?i),?\s*(?<![\w'])(?:u+h+m*|u+m+|e+r+m+|e+r|a+h+|h+m+|m{2,})(?![\w'])[,.]?\s*"
)
_REPEAT = re.compile(r"(?i)\b([a-z']+)(?:[,]?\s+\1\b)+")
_NEW_PARAGRAPH = re.compile(r"(?i)[,.]?\s*\bnew paragraph\b[,.]?\s*")
_NEW_LINE = re.compile(r"(?i)[,.]?\s*\bnew line\b[,.]?\s*")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")


def clean_transcript(text: str) -> str:
    text = _FILLER.sub(" ", text)
    text = _REPEAT.sub(r"\1", text)
    text = _NEW_PARAGRAPH.sub("\n\n", text)
    text = _NEW_LINE.sub("\n", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = re.sub(r"([,.;:!?])\1+", r"\1", text)
    text = re.sub(r"([?!])[.,]+", r"\1", text)
    text = re.sub(r"^[,.;:\s]+", "", text)
    text = _MULTI_SPACE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def profile_for(app: str) -> Profile:
    name = app.lower()
    if name in CODE_APPS:
        return "code"
    if name in CHAT_APPS:
        return "chat"
    return "prose"


def _sentence_case(text: str) -> str:
    return re.sub(
        r"(^|\n)(\s*)([a-z])", lambda m: m.group(1) + m.group(2) + m.group(3).upper(), text
    )


def format_for_app(text: str, app: str) -> str:
    if not text:
        return text
    profile = profile_for(app)
    single = "\n" not in text and len(re.findall(r"[.!?](?:\s|$)", text)) <= 1
    if profile == "code":
        if single:
            text = text.rstrip(".")
            if len(text) > 1 and text[0].isupper() and text[1].islower():
                text = text[0].lower() + text[1:]
        return text
    if profile == "chat":
        return text[:-1] if single and text.endswith(".") and not text.endswith("..") else text
    text = _sentence_case(text)
    if text[-1] not in ".!?…:":
        text += "."
    return text


class Paster(Protocol):
    async def paste(self, text: str) -> None: ...


class ClipboardPaster:
    async def paste(self, text: str) -> None:
        from backend.core.winutil import paste_text

        await asyncio.to_thread(paste_text, text)


@dataclass(frozen=True, slots=True)
class DictationResult:
    raw: str
    text: str
    app: str
    audio_s: float
    elapsed_s: float


class SmartDictation:
    def __init__(
        self,
        *,
        hub: AudioHub,
        stt: SpeechToText,
        paster: Paster,
        app_name: Callable[[], str] | None = None,
        bus: EventBus | None = None,
        min_s: float = 0.3,
        max_s: float = 120.0,
    ) -> None:
        self.hub = hub
        self.stt = stt
        self.paster = paster
        self.app_name = app_name or _foreground_app
        self.bus = bus
        self.min_s = min_s
        self.max_s = max_s
        self._frames: list[np.ndarray] = []
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Event | None = None

    @property
    def active(self) -> bool:
        return self._task is not None

    async def start(self) -> None:
        if self._task is not None:
            return
        self._frames = self.hub.preroll()[-max(1, round(0.25 * SAMPLE_RATE / 512)) :]
        self._ready = asyncio.Event()
        self._task = asyncio.get_running_loop().create_task(self._collect(), name="dictation")
        await self._ready.wait()

    async def _collect(self) -> None:
        limit = round(self.max_s * SAMPLE_RATE / 512)
        frames = self.hub.frames()
        assert self._ready is not None
        self._ready.set()
        async for frame in frames:
            self._frames.append(frame)
            if len(self._frames) >= limit:
                break

    async def stop(self) -> DictationResult | None:
        task, self._task = self._task, None
        if task is None:
            return None
        await asyncio.sleep(0.12)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        audio = np.concatenate(self._frames) if self._frames else np.zeros(0, np.int16)
        self._frames = []
        if len(audio) < self.min_s * SAMPLE_RATE:
            return None
        started = time.perf_counter()
        transcript = await self.stt.transcribe(audio)
        raw = transcript.text.strip()
        cleaned = clean_transcript(raw)
        if not cleaned:
            return None
        app = self.app_name()
        text = format_for_app(cleaned, app)
        await self.paster.paste(text)
        result = DictationResult(
            raw=raw,
            text=text,
            app=app,
            audio_s=len(audio) / SAMPLE_RATE,
            elapsed_s=time.perf_counter() - started,
        )
        if self.bus is not None:
            await self.bus.publish(
                AgentEvent(
                    type=EventType.DICTATION,
                    source=Layer.L1_IO,
                    payload={"text": text, "app": app, "audio_s": round(result.audio_s, 2)},
                )
            )
        return result


def _foreground_app() -> str:
    from backend.core.winutil import foreground_app

    return foreground_app()


class PushToTalk:
    def __init__(
        self,
        combo: Collection[str],
        *,
        on_press: Callable[[], Any],
        on_release: Callable[[], Any],
    ) -> None:
        self.combo = frozenset(k.lower() for k in combo)
        self._on_press = on_press
        self._on_release = on_release
        self._held: set[str] = set()
        self._active = False
        self._listener: Any = None

    def key_down(self, name: str) -> None:
        self._held.add(name)
        if not self._active and self.combo <= self._held:
            self._active = True
            self._on_press()

    def key_up(self, name: str) -> None:
        self._held.discard(name)
        if self._active and not (self._held & self.combo):
            self._active = False
            self._on_release()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        from pynput import keyboard

        def name_of(key: Any) -> str:
            if isinstance(key, keyboard.KeyCode):
                vk = getattr(key, "vk", None)
                if vk is not None and 0x30 <= vk <= 0x5A:
                    return chr(vk).lower()
                return (key.char or "").lower()
            raw = key.name
            for mod in ("ctrl", "alt", "shift"):
                if raw.startswith(mod):
                    return mod
            return "win" if raw.startswith("cmd") else raw

        self._listener = keyboard.Listener(
            on_press=lambda k: loop.call_soon_threadsafe(self.key_down, name_of(k)),
            on_release=lambda k: loop.call_soon_threadsafe(self.key_up, name_of(k)),
        )
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


def parse_combo(text: str) -> frozenset[str]:
    keys = frozenset(part.strip().lower() for part in text.split("+") if part.strip())
    if not keys:
        raise ValueError("hotkey must not be empty")
    return keys
