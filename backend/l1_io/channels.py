from __future__ import annotations

import asyncio
import contextlib
import io
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from backend.core.schemas import AgentEvent, EventType, ExecutionMode

if TYPE_CHECKING:
    from backend.core.bus import EventBus, Subscription
    from backend.core.state import AgentState
    from backend.l1_io.stt import SpeechToText
    from backend.l1_io.tts import TextToSpeech
    from backend.l6_verification.permission_gate import PermissionGate

logger = logging.getLogger(__name__)

OPUS_RATES = (8_000, 12_000, 16_000, 24_000, 48_000)
HELP = (
    "Send a task as text or a voice note and I'll do it on the PC.\n"
    "/status - what I'm doing\n"
    "/stop - emergency stop\n"
    "/resume - clear a stop so new tasks can run\n"
    "/mode manual|auto|autonomous - change how much needs approval"
)

Runner = Callable[[str, "IncomingMessage"], Awaitable[str]]
Screenshot = Callable[[], Awaitable[bytes | None]]


class Verdict(StrEnum):
    FORBIDDEN = "forbidden"
    STARTED = "started"
    BUSY = "busy"
    COMMAND = "command"
    IGNORED = "ignored"


@dataclass(frozen=True, slots=True)
class IncomingMessage:
    channel: str
    sender_id: str
    chat_id: str
    text: str = ""
    audio: np.ndarray | None = field(default=None, repr=False)
    sender_name: str = ""

    @property
    def is_voice(self) -> bool:
        return self.audio is not None


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    voice: bytes | None = None
    photo: bytes | None = None


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    call_id: str
    tool: str
    arguments: dict[str, Any]
    tier: int
    summary: str | None
    timeout_s: float

    def describe(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.arguments.items())
        if len(args) > 300:
            args = args[:297] + "..."
        lines = [f"Approval needed (tier {self.tier}): {self.tool}"]
        if self.summary:
            lines.append(self.summary)
        if args:
            lines.append(args)
        lines.append(f"Auto-denied in {self.timeout_s:.0f} s.")
        return "\n".join(lines)


class ChannelAdapter(Protocol):
    name: str

    async def start(self, bridge: ChannelBridge) -> None: ...

    async def stop(self) -> None: ...

    async def send(self, chat_id: str, reply: Reply) -> None: ...

    async def request_approval(self, request: ApprovalRequest) -> None: ...

    async def approval_closed(self, call_id: str, outcome: str) -> None: ...


class SenderAllowlist:
    def __init__(self, allowed: Mapping[str, Iterable[str | int]] | None = None) -> None:
        self._allowed: dict[str, frozenset[str]] = {}
        for channel, senders in (allowed or {}).items():
            self.set(channel, senders)

    def set(self, channel: str, senders: Iterable[str | int]) -> None:
        self._allowed[channel] = frozenset(str(s).strip() for s in senders if str(s).strip())

    def allows(self, channel: str, sender_id: str | int) -> bool:
        members = self._allowed.get(channel, frozenset())
        return "*" in members or str(sender_id) in members

    def members(self, channel: str) -> list[str]:
        return sorted(m for m in self._allowed.get(channel, frozenset()) if m != "*")


class ChannelBridge:
    def __init__(
        self,
        *,
        allowlist: SenderAllowlist,
        runner: Runner,
        gate: PermissionGate | None = None,
        state: AgentState | None = None,
        bus: EventBus | None = None,
        stt: SpeechToText | None = None,
        tts: TextToSpeech | None = None,
        screenshot: Screenshot | None = None,
    ) -> None:
        self.allowlist = allowlist
        self.runner = runner
        self.gate = gate
        self.state = state
        self.bus = bus
        self.stt = stt
        self.tts = tts
        self.screenshot = screenshot
        self.adapters: dict[str, ChannelAdapter] = {}
        self.rejected = 0
        self._subs: list[Subscription] = []
        self._run: asyncio.Task[None] | None = None
        self._goal = ""
        self._started = False

    def add(self, adapter: ChannelAdapter) -> None:
        if adapter.name in self.adapters:
            raise ValueError(f"channel {adapter.name!r} already added")
        self.adapters[adapter.name] = adapter

    @property
    def busy(self) -> bool:
        return self._run is not None and not self._run.done()

    async def start(self) -> None:
        if self.bus is not None:
            self._subs.append(
                self.bus.subscribe(
                    self._on_permission,
                    EventType.PERMISSION_REQUESTED,
                    EventType.PERMISSION_GRANTED,
                    EventType.PERMISSION_DENIED,
                    EventType.PERMISSION_TIMEOUT,
                    name="remote.approvals",
                )
            )
            self._subs.append(self.bus.subscribe(self._forward, name="remote.events"))
        for adapter in self.adapters.values():
            await adapter.start(self)
        self._started = True

    async def stop(self) -> None:
        for sub in self._subs:
            if self.bus is not None:
                self.bus.unsubscribe(sub)
        self._subs.clear()
        if self._run is not None and not self._run.done():
            self._run.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._run
        for adapter in self.adapters.values():
            try:
                await adapter.stop()
            except Exception:
                logger.exception("failed to stop channel %s", adapter.name)
        self._started = False

    async def __aenter__(self) -> ChannelBridge:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    def allowed(self, channel: str, sender_id: str | int) -> bool:
        return self.allowlist.allows(channel, sender_id)

    def reject(self, channel: str, sender_id: str | int, name: str = "") -> Verdict:
        self.rejected += 1
        logger.warning(
            "dropped %s message from unauthorized sender %s%s",
            channel,
            sender_id,
            f" ({name})" if name else "",
        )
        return Verdict.FORBIDDEN

    async def handle(self, msg: IncomingMessage) -> Verdict:
        if not self.allowed(msg.channel, msg.sender_id):
            return self.reject(msg.channel, msg.sender_id, msg.sender_name)
        text = msg.text.strip()
        if msg.audio is not None:
            if self.stt is None:
                await self._reply(msg, Reply("Voice notes aren't set up; please type the task."))
                return Verdict.IGNORED
            try:
                text = (await self.stt.transcribe(msg.audio)).text.strip()
            except Exception as exc:
                logger.exception("voice note transcription failed")
                await self._reply(msg, Reply(f"Couldn't transcribe that ({type(exc).__name__})."))
                return Verdict.IGNORED
            if not text:
                await self._reply(msg, Reply("I couldn't hear anything in that voice note."))
                return Verdict.IGNORED
            await self._reply(msg, Reply(f'Heard: "{text}"'))
        if not text:
            return Verdict.IGNORED
        if text.startswith("/"):
            await self._command(msg, text)
            return Verdict.COMMAND
        if self.state is not None and self.state.halted:
            await self._reply(msg, Reply("I'm stopped. Send /resume first, then the task again."))
            return Verdict.IGNORED
        if self.busy:
            await self._reply(msg, Reply(f"Busy with: {self._goal}\nSend /stop to cancel it."))
            return Verdict.BUSY
        self._goal = text
        self._run = asyncio.get_running_loop().create_task(self._execute(text, msg))
        return Verdict.STARTED

    async def wait_idle(self) -> None:
        if self._run is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._run

    def decide(self, channel: str, sender_id: str | int, call_id: str, approved: bool) -> bool:
        if not self.allowed(channel, sender_id):
            self.reject(channel, sender_id)
            return False
        if self.gate is None:
            return False
        return self.gate.resolve(call_id, approved, by=f"{channel}:{sender_id}")

    async def _execute(self, text: str, msg: IncomingMessage) -> None:
        try:
            if self.state is not None:
                task = self.state.track(self.runner(text, msg), name="remote-run")
                answer = await task
            else:
                answer = await self.runner(text, msg)
        except asyncio.CancelledError:
            if self.state is not None and self.state.halted:
                await self._reply(msg, Reply("Stopped."))
                return
            raise
        except Exception as exc:
            logger.exception("remote task failed")
            await self._reply(msg, Reply(f"That failed: {type(exc).__name__}: {exc}"))
            return
        reply = Reply(answer or "Done.")
        if msg.is_voice and self.tts is not None:
            reply = Reply(reply.text, voice=await self._speak(reply.text))
        if self.screenshot is not None:
            try:
                photo = await self.screenshot()
            except Exception:
                logger.exception("screenshot proof failed")
                photo = None
            reply = Reply(reply.text, voice=reply.voice, photo=photo)
        await self._reply(msg, reply)

    async def _speak(self, text: str) -> bytes | None:
        assert self.tts is not None
        try:
            pieces: list[np.ndarray] = []
            rate = 0
            async for chunk in self.tts.stream(text):
                pieces.append(np.asarray(chunk.samples, dtype=np.float32).reshape(-1))
                rate = chunk.rate
            if not pieces:
                return None
            return encode_voice_note(np.concatenate(pieces), rate)
        except Exception:
            logger.exception("voice reply failed")
            return None

    async def _command(self, msg: IncomingMessage, text: str) -> None:
        name, _, arg = text[1:].partition(" ")
        name = name.split("@", 1)[0].lower()
        arg = arg.strip().lower()
        who = f"{msg.channel}:{msg.sender_id}"
        if name in {"start", "help"}:
            await self._reply(msg, Reply(HELP))
        elif name == "status":
            await self._reply(msg, Reply(self.status()))
        elif name == "stop":
            if self.state is None:
                await self._reply(msg, Reply("Stop isn't available here."))
                return
            self.state.halt("remote stop", triggered_by=who)
            await self._reply(msg, Reply("Emergency stop sent. Send /resume when ready."))
        elif name == "resume":
            if self.state is not None and self.state.halted:
                await self.state.wait_idle()
                self.state.reset_halt()
                await self._reply(msg, Reply("Resumed. Send a task."))
            else:
                await self._reply(msg, Reply("Nothing to resume."))
        elif name == "mode":
            await self._set_mode(msg, arg)
        else:
            await self._reply(msg, Reply(f"Unknown command /{name}.\n\n{HELP}"))

    async def _set_mode(self, msg: IncomingMessage, arg: str) -> None:
        if self.state is None:
            await self._reply(msg, Reply("Mode can't be changed here."))
            return
        try:
            mode = ExecutionMode(arg)
        except ValueError:
            current = self.state.mode.value
            await self._reply(msg, Reply(f"Mode is {current}. Use /mode manual|auto|autonomous."))
            return
        await self.state.set_mode(mode)
        await self._reply(msg, Reply(f"Mode set to {mode.value}."))

    def status(self) -> str:
        lines = []
        if self.state is not None:
            lines.append(f"Mode: {self.state.mode.value}")
            if self.state.halted:
                lines.append("Stopped (send /resume).")
        lines.append(f"Working on: {self._goal}" if self.busy else "Idle.")
        if self.gate is not None and self.gate.pending:
            lines.append(f"Waiting for {len(self.gate.pending)} approval(s).")
        return "\n".join(lines)

    async def _reply(self, msg: IncomingMessage, reply: Reply) -> None:
        adapter = self.adapters.get(msg.channel)
        if adapter is None:
            return
        try:
            await adapter.send(msg.chat_id, reply)
        except Exception:
            logger.exception("failed to reply on %s", msg.channel)

    async def _on_permission(self, event: AgentEvent) -> None:
        call_id = event.correlation_id
        if call_id is None:
            return
        p = event.payload
        if event.type is EventType.PERMISSION_REQUESTED:
            call = p["call"]
            request = ApprovalRequest(
                call_id=call_id,
                tool=call["name"],
                arguments=call.get("arguments", {}),
                tier=int(call["risk_tier"]),
                summary=p.get("summary"),
                timeout_s=float(p.get("timeout_s", 60.0)),
            )
            await self._each(lambda a: a.request_approval(request))
            return
        if event.type is EventType.PERMISSION_TIMEOUT:
            outcome = "Timed out (denied)."
        else:
            approved = event.type is EventType.PERMISSION_GRANTED
            if p.get("decided_by") == "policy":
                return
            outcome = f"{'Approved' if approved else 'Denied'} by {p.get('decided_by', '?')}."
        await self._each(lambda a: a.approval_closed(call_id, outcome))

    async def _forward(self, event: AgentEvent) -> None:
        for adapter in list(self.adapters.values()):
            handler = getattr(adapter, "on_event", None)
            if handler is None:
                continue
            try:
                await handler(event)
            except Exception:
                logger.exception("channel %s failed to forward an event", adapter.name)

    async def _each(self, action: Callable[[ChannelAdapter], Awaitable[None]]) -> None:
        for adapter in list(self.adapters.values()):
            try:
                await action(adapter)
            except Exception:
                logger.exception("channel %s failed an approval update", adapter.name)


def encode_voice_note(samples: np.ndarray, rate: int) -> bytes:
    import soundfile as sf

    from backend.l1_io.audio import resample

    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if rate not in OPUS_RATES:
        data = resample(data, rate, 48_000)
        rate = 48_000
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(data, -1.0, 1.0), rate, format="OGG", subtype="OPUS")
    return buffer.getvalue()


def decode_voice_note(data: bytes) -> np.ndarray:
    import soundfile as sf

    from backend.l1_io.audio import SAMPLE_RATE, resample

    samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1).astype(np.float32)
    return resample(mono, int(rate), SAMPLE_RATE).astype(np.float32)
