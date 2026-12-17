from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import re
import time
import tomllib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Self

from backend.core.schemas import (
    AgentEvent,
    ErrorInfo,
    EventType,
    Layer,
    ModelUsage,
    ThoughtChunk,
    ThoughtSteered,
    new_id,
)
from backend.l3_reasoning.key_vault import KeyVault
from backend.l3_reasoning.usage_tracker import BudgetExceededError, UsageTracker

if TYPE_CHECKING:
    from backend.core.bus import EventBus
    from backend.core.state import AgentState

logger = logging.getLogger(__name__)

Message = dict[str, Any]
CompletionFn = Callable[..., Awaitable[Any]]
SteerGuard = Callable[["ThoughtStream", int], Awaitable[bool]]
Strategy = Literal["native_prefill", "synthetic_continuation"]

FAILOVER_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
ROUTE_BROKEN_STATUSES = frozenset({401, 402, 403, 404})
KEYLESS_PROVIDERS = frozenset({"ollama", "ollama_chat", "local"})

STEER_MARKER = "\n[steer: {note}]\n"
SYNTHETIC_TEMPLATE = (
    "You were partway through reasoning about the request above. "
    "Your reasoning so far was:\n<partial_reasoning>\n{prefix}\n</partial_reasoning>\n"
    "{note_block}"
    "Continue the reasoning from exactly where it stopped. Do not repeat or summarise the "
    "partial reasoning; output only the continuation, then your final answer."
)
NOTE_BLOCK = (
    "The user interrupted with this steering note, which takes priority over your earlier "
    "direction:\n<steering_note>\n{note}\n</steering_note>\n"
)


class GatewayError(RuntimeError):
    pass


class NonRetryableModelError(GatewayError):
    pass


class SteeringRejectedError(GatewayError):
    pass


@dataclass(frozen=True, slots=True)
class AttemptFailure:
    route: str
    error_type: str
    status: int | None
    message: str


class AllRoutesFailedError(GatewayError):
    def __init__(self, role: str, failures: Sequence[AttemptFailure]) -> None:
        self.failures = list(failures)
        detail = "; ".join(f"{f.route}: {f.error_type} ({f.status})" for f in failures)
        super().__init__(f"all routes failed for role {role!r}: {detail or 'no attempts'}")


@dataclass(frozen=True, slots=True)
class ModelRoute:
    name: str
    model: str
    provider: str
    tier: Literal["free", "byok"] = "free"
    supports_prefill: bool = False
    think_tags: bool = False
    api_base: str | None = None
    timeout_s: float = 60.0
    input_cost_per_mtok: float | None = None
    output_cost_per_mtok: float | None = None

    @property
    def strategy(self) -> Strategy:
        return "native_prefill" if self.supports_prefill else "synthetic_continuation"

    @property
    def needs_key(self) -> bool:
        return self.provider not in KEYLESS_PROVIDERS

    @property
    def may_cost(self) -> bool:
        priced = (self.input_cost_per_mtok or 0) > 0 or (self.output_cost_per_mtok or 0) > 0
        return self.tier == "byok" or priced


@dataclass(frozen=True, slots=True)
class StreamDelta:
    kind: Literal["thought", "text", "steered", "failover"]
    text: str = ""
    cut_offset: int | None = None
    route: str | None = None


@dataclass(frozen=True, slots=True)
class CompletionResult:
    stream_id: str
    route: str
    model: str
    thought: str
    text: str
    tool_calls: list[dict[str, Any]]
    usage: list[ModelUsage]
    steer_count: int

    @property
    def total_cost_usd(self) -> float:
        return sum(u.cost_usd for u in self.usage)


@dataclass(frozen=True, slots=True)
class _Continuation:
    prefix: str
    note: str | None = None


@dataclass(frozen=True, slots=True)
class _End:
    generation: int


def load_routes(path: str | Path) -> dict[str, list[ModelRoute]]:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    roles = data.get("roles", {})
    if not isinstance(roles, dict) or not roles:
        raise GatewayError(f"{path}: no [roles] defined")
    routes: dict[str, list[ModelRoute]] = {}
    for role, entries in roles.items():
        try:
            routes[role] = [ModelRoute(**entry) for entry in entries]
        except TypeError as exc:
            raise GatewayError(f"{path}: invalid route in role {role!r}: {exc}") from None
    return routes


class ThinkTagParser:
    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self, *, inside: bool = False) -> None:
        self.inside = inside
        self._buf = ""

    def feed(self, text: str) -> list[tuple[Literal["thought", "text"], str]]:
        self._buf += text
        out: list[tuple[Literal["thought", "text"], str]] = []
        while self._buf:
            tag = self.CLOSE if self.inside else self.OPEN
            idx = self._buf.find(tag)
            if idx >= 0:
                if idx:
                    out.append((self._kind, self._buf[:idx]))
                self._buf = self._buf[idx + len(tag) :]
                self.inside = not self.inside
                continue
            keep = _partial_suffix(self._buf, tag)
            emit = self._buf[: len(self._buf) - keep]
            if emit:
                out.append((self._kind, emit))
            self._buf = self._buf[len(self._buf) - keep :]
            break
        return out

    def flush(self) -> list[tuple[Literal["thought", "text"], str]]:
        out = [(self._kind, self._buf)] if self._buf else []
        self._buf = ""
        return out

    @property
    def _kind(self) -> Literal["thought", "text"]:
        return "thought" if self.inside else "text"


def _partial_suffix(text: str, tag: str) -> int:
    for k in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


def _status(exc: BaseException) -> int | None:
    for attr in ("status_code", "status", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


_JSON_MESSAGE = re.compile(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"')
_LITELLM_PREFIX = re.compile(r"^(?:litellm\.)?[A-Za-z_]+(?:Error|Exception)\s*[:-]\s*")


def brief_error(route_name: str, exc: BaseException, status: int | None, limit: int = 160) -> str:
    text = str(exc)
    found = _JSON_MESSAGE.search(text)
    if found:
        text = found.group(1)
    else:
        text = text.split("Original exception")[0].strip().splitlines()[0] if text.strip() else ""
        previous = None
        while text != previous:
            previous, text = text, _LITELLM_PREFIX.sub("", text).strip()
    text = text.replace("\\n", " ").strip() or type(exc).__name__
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    code = f" ({status})" if status else ""
    return f"{route_name} failed{code}: {text} Trying the next model."


def _classify(exc: BaseException) -> Literal["failover", "broken", "fatal"]:
    if "ContextWindowExceeded" in type(exc).__name__:
        return "failover"
    status = _status(exc)
    if status in ROUTE_BROKEN_STATUSES:
        return "broken"
    if status in FAILOVER_STATUSES:
        return "failover"
    if status is not None and 400 <= status < 500:
        return "fatal"
    return "failover"


def estimate_tokens(value: Any) -> int:
    if isinstance(value, str):
        return max(1, (len(value) + 3) // 4) if value else 0
    if isinstance(value, Mapping):
        if value.get("type") in {"image_url", "image"}:
            return 1000
        return sum(estimate_tokens(v) for v in value.values())
    if isinstance(value, list | tuple):
        return sum(estimate_tokens(v) for v in value)
    return 0


async def _litellm_acompletion(**kwargs: Any) -> Any:
    import litellm

    litellm.suppress_debug_info = True
    return await litellm.acompletion(**kwargs)


async def _aclose(stream: Any) -> None:
    closer = getattr(stream, "aclose", None)
    if closer is None:
        return
    with contextlib.suppress(Exception):
        await closer()


class ModelGateway:
    def __init__(
        self,
        routes: Mapping[str, Sequence[ModelRoute]],
        *,
        vault: KeyVault,
        tracker: UsageTracker | None = None,
        bus: EventBus | None = None,
        state: AgentState | None = None,
        completion_fn: CompletionFn | None = None,
        rate_limit_cooldown_s: float = 30.0,
        broken_cooldown_s: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._routes = {role: list(rs) for role, rs in routes.items()}
        for role, rs in self._routes.items():
            names = [r.name for r in rs]
            if len(names) != len(set(names)):
                raise GatewayError(f"duplicate route names in role {role!r}")
        self.vault = vault
        self.tracker = tracker
        self.bus = bus
        self.state = state
        self._completion = completion_fn or _litellm_acompletion
        self._rate_limit_cooldown_s = rate_limit_cooldown_s
        self._broken_cooldown_s = broken_cooldown_s
        self._clock = clock
        self._cooldown_until: dict[str, float] = {}
        self._pins: dict[str, str] = {}
        self._pro = False
        self._live: dict[str, ThoughtStream] = {}

    @classmethod
    def from_config(cls, path: str | Path, **kwargs: Any) -> ModelGateway:
        return cls(load_routes(path), **kwargs)

    async def warmup(self) -> None:
        if self._completion is _litellm_acompletion:
            await asyncio.to_thread(importlib.import_module, "litellm")

    @property
    def roles(self) -> list[str]:
        return list(self._routes)

    @property
    def pro_enabled(self) -> bool:
        return self._pro

    def set_pro(self, enabled: bool) -> None:
        self._pro = enabled

    def pin(self, role: str, route_name: str | None) -> None:
        if route_name is None:
            self._pins.pop(role, None)
            return
        if route_name not in {r.name for r in self._role_routes(role)}:
            raise GatewayError(f"unknown route {route_name!r} for role {role!r}")
        self._pins[role] = route_name

    def routes(self, role: str) -> list[ModelRoute]:
        return list(self._role_routes(role))

    def has_role(self, role: str) -> bool:
        return bool(self._routes.get(role))

    def pinned(self, role: str) -> str | None:
        return self._pins.get(role)

    def live_stream(self, stream_id: str) -> ThoughtStream | None:
        return self._live.get(stream_id)

    async def steer(self, stream_id: str, cut_offset: int, steering_text: str) -> ThoughtSteered:
        stream = self._live.get(stream_id)
        if stream is None:
            raise SteeringRejectedError("that thought has already finished")
        return await stream.steer(cut_offset, steering_text)

    def candidates(self, role: str, *, prefer: ModelRoute | None = None) -> list[ModelRoute]:
        pinned = self._pins.get(role)
        usable = [
            r
            for r in self._role_routes(role)
            if (self._pro or r.tier == "free" or r.name == pinned)
            and (not r.needs_key or self.vault.has(r.provider))
        ]
        if not usable:
            raise GatewayError(f"no usable routes for role {role!r} (missing API keys?)")

        def rank(route: ModelRoute) -> tuple[int, int, int]:
            preferred = 0 if prefer is not None and route.name == prefer.name else 1
            pin = 0 if route.name == pinned else 1
            tier = 0 if (self._pro and route.tier == "byok") else 1
            return preferred, pin, tier

        ordered = sorted(usable, key=rank)
        now = self._clock()
        ready = [r for r in ordered if self._cooldown_until.get(r.name, 0.0) <= now]
        cooling = [r for r in ordered if self._cooldown_until.get(r.name, 0.0) > now]
        return ready + cooling

    def cooldown_remaining(self, route_name: str) -> float:
        return max(0.0, self._cooldown_until.get(route_name, 0.0) - self._clock())

    def stream(
        self,
        role: str,
        messages: Sequence[Message],
        *,
        session_id: str | None = None,
        steer_guard: SteerGuard | None = None,
        **kwargs: Any,
    ) -> ThoughtStream:
        self._role_routes(role)
        return ThoughtStream(
            self,
            role,
            list(messages),
            session_id=session_id,
            steer_guard=steer_guard,
            extra=kwargs,
        )

    async def complete(
        self,
        role: str,
        messages: Sequence[Message],
        *,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> CompletionResult:
        async with self.stream(role, messages, session_id=session_id, **kwargs) as stream:
            return await stream.result()

    def cost(self, route: ModelRoute, prompt_tokens: int, completion_tokens: int) -> float:
        if route.input_cost_per_mtok is not None or route.output_cost_per_mtok is not None:
            return (
                prompt_tokens * (route.input_cost_per_mtok or 0.0)
                + completion_tokens * (route.output_cost_per_mtok or 0.0)
            ) / 1_000_000
        if route.tier == "free":
            return 0.0
        try:
            import litellm

            prompt_cost, completion_cost = litellm.cost_per_token(
                model=route.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            return float(prompt_cost) + float(completion_cost)
        except Exception:
            logger.warning("no pricing for %s; recording $0", route.model)
            return 0.0

    def _role_routes(self, role: str) -> list[ModelRoute]:
        if role not in self._routes:
            raise GatewayError(f"unknown role {role!r}")
        return self._routes[role]

    def _cooldown(self, route: ModelRoute, kind: str, status: int | None) -> None:
        if kind == "broken":
            seconds = self._broken_cooldown_s
        elif status == 429:
            seconds = self._rate_limit_cooldown_s
        else:
            return
        self._cooldown_until[route.name] = self._clock() + seconds

    async def _publish(self, event: AgentEvent) -> None:
        if self.bus is not None:
            await self.bus.publish(event)


class ThoughtStream:
    def __init__(
        self,
        gateway: ModelGateway,
        role: str,
        messages: list[Message],
        *,
        session_id: str | None,
        steer_guard: SteerGuard | None,
        extra: dict[str, Any],
    ) -> None:
        self.id = new_id()
        self.role = role
        self.messages = messages
        self.session_id = session_id
        self.thought = ""
        self.text = ""
        self.usage: list[ModelUsage] = []
        self.route: ModelRoute | None = None
        self.steer_count = 0
        self._gw = gateway
        self._guard = steer_guard
        self._extra = extra
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._queue: asyncio.Queue[StreamDelta | _End | BaseException] = asyncio.Queue()
        self._producer: asyncio.Task[None] | None = None
        self._generation = 0
        self._chunk_index = 0
        self._done = asyncio.Event()
        self._error: BaseException | None = None
        self._stopping = False
        self._steer_lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def __aiter__(self) -> AsyncIterator[StreamDelta]:
        self.start()
        return self._iterate()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [self._tool_calls[i] for i in sorted(self._tool_calls)]

    def start(self) -> None:
        if self._producer is None and not self._done.is_set():
            self._gw._live[self.id] = self
            self._spawn(None)

    async def result(self) -> CompletionResult:
        self.start()
        try:
            await self._done.wait()
        except asyncio.CancelledError:
            await self.aclose()
            raise
        if self._error is not None:
            raise self._error
        route = self.route
        assert route is not None
        return CompletionResult(
            stream_id=self.id,
            route=route.name,
            model=route.model,
            thought=self.thought,
            text=self.text,
            tool_calls=self.tool_calls,
            usage=list(self.usage),
            steer_count=self.steer_count,
        )

    async def aclose(self) -> None:
        self._gw._live.pop(self.id, None)
        await self._stop_producer()
        if not self._done.is_set():
            self._generation += 1
            self._error = self._error or GatewayError("stream closed")
            self._done.set()

    async def steer(self, cut_offset: int, steering_text: str) -> ThoughtSteered:
        note = steering_text.strip()
        if not note:
            raise ValueError("steering text must not be empty")
        async with self._steer_lock:
            if not 0 <= cut_offset <= len(self.thought):
                raise ValueError(
                    f"cut_offset {cut_offset} outside thought (len {len(self.thought)})"
                )
            if self._guard is not None and not await self._guard(self, cut_offset):
                raise SteeringRejectedError("steering rejected by guard")
            await self._stop_producer()
            kept = self.thought[:cut_offset]
            route = self.route or self._gw.candidates(self.role)[0]
            marker = STEER_MARKER.format(note=note)
            self._generation += 1
            self.thought = kept + marker
            self.text = ""
            self._tool_calls.clear()
            self.steer_count += 1
            self._error = None
            self._done.clear()
            steered = ThoughtSteered(
                stream_id=self.id,
                cut_offset=cut_offset,
                kept_prefix=kept,
                steering_text=note,
                strategy=route.strategy,
            )
            self._queue.put_nowait(StreamDelta(kind="steered", text=marker, cut_offset=cut_offset))
            await self._gw._publish(
                AgentEvent(
                    type=EventType.THOUGHT_STEERED,
                    source=Layer.L3_REASONING,
                    session_id=self.session_id,
                    correlation_id=self.id,
                    payload=steered,
                )
            )
            self._spawn(_Continuation(prefix=kept, note=note))
            return steered

    def _spawn(self, continuation: _Continuation | None) -> None:
        coro = self._run(continuation, self._generation)
        state = self._gw.state
        if state is not None:
            self._producer = state.track(coro, name=f"stream:{self.id}")
        else:
            self._producer = asyncio.get_running_loop().create_task(coro, name=f"stream:{self.id}")

    async def _stop_producer(self) -> None:
        task = self._producer
        self._producer = None
        if task is None or task.done():
            return
        self._stopping = True
        try:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        finally:
            self._stopping = False

    async def _iterate(self) -> AsyncIterator[StreamDelta]:
        while True:
            item = await self._queue.get()
            if isinstance(item, _End):
                if item.generation == self._generation:
                    return
                continue
            if isinstance(item, BaseException):
                raise item
            yield item

    async def _run(self, continuation: _Continuation | None, generation: int) -> None:
        try:
            await self._attempt_all(continuation)
        except asyncio.CancelledError:
            if not self._stopping and generation == self._generation:
                self._error = GatewayError("stream cancelled")
                self._queue.put_nowait(self._error)
                self._queue.put_nowait(_End(generation))
                self._done.set()
            raise
        except Exception as exc:
            if generation == self._generation:
                self._error = exc
                self._queue.put_nowait(exc)
        if generation == self._generation:
            self._queue.put_nowait(_End(generation))
            self._done.set()

    async def _attempt_all(self, continuation: _Continuation | None) -> None:
        failures: list[AttemptFailure] = []
        budget_blocked = False
        candidates = self._gw.candidates(self.role, prefer=self.route)
        for index, route in enumerate(candidates):
            if route.may_cost and self._gw.tracker is not None:
                try:
                    await self._gw.tracker.ensure_within_budget()
                except BudgetExceededError:
                    budget_blocked = True
                    logger.info("skipping %s: daily budget reached", route.name)
                    continue
            before = len(self.thought) + len(self.text)
            failure = await self._stream_route(route, continuation)
            if failure is None:
                return
            failures.append(failure)
            if len(self.thought) + len(self.text) > before:
                continuation = _Continuation(prefix=self.thought) if self.thought else None
                self.text = ""
                self._tool_calls.clear()
                if index + 1 < len(candidates):
                    self._queue.put_nowait(
                        StreamDelta(
                            kind="failover",
                            cut_offset=len(self.thought),
                            route=candidates[index + 1].name,
                        )
                    )
        if not failures and budget_blocked:
            raise BudgetExceededError("daily budget reached and no free route is available")
        raise AllRoutesFailedError(self.role, failures)

    def _build_messages(self, route: ModelRoute, cont: _Continuation | None) -> list[Message]:
        if cont is None:
            return list(self.messages)
        if route.supports_prefill:
            marker = STEER_MARKER.format(note=cont.note) if cont.note else ""
            opener = ThinkTagParser.OPEN if route.think_tags else ""
            prefill = {"role": "assistant", "content": f"{opener}{cont.prefix}{marker}"}
            return [*self.messages, prefill]
        note_block = NOTE_BLOCK.format(note=cont.note) if cont.note else ""
        anchor = SYNTHETIC_TEMPLATE.format(prefix=cont.prefix, note_block=note_block)
        return [*self.messages, {"role": "user", "content": anchor}]

    async def _stream_route(
        self, route: ModelRoute, continuation: _Continuation | None
    ) -> AttemptFailure | None:
        self.route = route
        messages = self._build_messages(route, continuation)
        kwargs: dict[str, Any] = {
            **self._extra,
            "model": route.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "timeout": route.timeout_s,
            "drop_params": True,
        }
        if route.api_base:
            kwargs["api_base"] = route.api_base
        if route.needs_key:
            key = self._gw.vault.get(route.provider)
            if key is None:
                return AttemptFailure(route.name, "MissingKey", None, "no API key configured")
            kwargs["api_key"] = key.get_secret_value()

        in_prefill = continuation is not None and route.supports_prefill and route.think_tags
        parser = ThinkTagParser(inside=in_prefill) if route.think_tags else None
        started = time.perf_counter()
        ttft_ms: float | None = None
        reported: tuple[int, int] | None = None
        out_chars = 0
        stream: Any = None
        failure: AttemptFailure | None = None
        brief = ""
        fatal: tuple[str, int | None, str] | None = None
        try:
            stream = await self._gw._completion(**kwargs)
            async for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None and getattr(usage, "prompt_tokens", None) is not None:
                    reported = (int(usage.prompt_tokens), int(usage.completion_tokens or 0))
                for choice in getattr(chunk, "choices", None) or []:
                    delta = getattr(choice, "delta", None)
                    if delta is None:
                        continue
                    reasoning = getattr(delta, "reasoning_content", None)
                    content = getattr(delta, "content", None)
                    tool_deltas = getattr(delta, "tool_calls", None)
                    if ttft_ms is None and (reasoning or content or tool_deltas):
                        ttft_ms = (time.perf_counter() - started) * 1000
                    if reasoning:
                        out_chars += len(reasoning)
                        await self._emit("thought", reasoning)
                    if content:
                        out_chars += len(content)
                        pieces = parser.feed(content) if parser else [("text", content)]
                        for kind, piece in pieces:
                            await self._emit(kind, piece)
                    if tool_deltas:
                        out_chars += self._merge_tool_calls(tool_deltas)
            if parser is not None:
                for kind, piece in parser.flush():
                    await self._emit(kind, piece)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            kind = _classify(exc)
            status = _status(exc)
            message = self._gw.vault.redact(f"{type(exc).__name__}: {exc}")
            if kind == "fatal":
                fatal = (type(exc).__name__, status, message)
            else:
                self._gw._cooldown(route, kind, status)
                failure = AttemptFailure(route.name, type(exc).__name__, status, message)
                brief = self._gw.vault.redact(brief_error(route.name, exc, status))
        finally:
            await _aclose(stream)
            if reported is not None or out_chars:
                await self._record_usage(route, messages, reported, out_chars, ttft_ms)

        if fatal is not None:
            raise NonRetryableModelError(f"{route.name}: {fatal[2]}")
        if failure is not None:
            logger.warning("route %s failed: %s", route.name, failure.message)
            await self._gw._publish(
                AgentEvent(
                    type=EventType.ERROR,
                    source=Layer.L3_REASONING,
                    session_id=self.session_id,
                    correlation_id=self.id,
                    payload=ErrorInfo(
                        message=brief or failure.message,
                        error_type=failure.error_type,
                        recoverable=True,
                    ),
                )
            )
        return failure

    async def _emit(self, kind: Literal["thought", "text"], text: str) -> None:
        if not text:
            return
        if kind == "thought":
            self.thought += text
            index = self._chunk_index
            self._chunk_index += 1
            await self._gw._publish(
                AgentEvent(
                    type=EventType.THOUGHT_CHUNK,
                    source=Layer.L3_REASONING,
                    session_id=self.session_id,
                    correlation_id=self.id,
                    payload=ThoughtChunk(stream_id=self.id, index=index, text=text),
                )
            )
        else:
            self.text += text
        self._queue.put_nowait(StreamDelta(kind=kind, text=text))

    def _merge_tool_calls(self, deltas: Sequence[Any]) -> int:
        added = 0
        for position, delta in enumerate(deltas):
            index = getattr(delta, "index", None)
            index = position if index is None else int(index)
            slot = self._tool_calls.setdefault(index, {"id": None, "name": "", "arguments": ""})
            if getattr(delta, "id", None):
                slot["id"] = delta.id
            function = getattr(delta, "function", None)
            if function is not None:
                name = getattr(function, "name", None)
                args = getattr(function, "arguments", None)
                if name:
                    slot["name"] += name
                if args:
                    slot["arguments"] += args
                    added += len(args)
        return added

    async def _record_usage(
        self,
        route: ModelRoute,
        messages: list[Message],
        reported: tuple[int, int] | None,
        out_chars: int,
        ttft_ms: float | None,
    ) -> None:
        if reported is not None:
            prompt_tokens, completion_tokens = reported
        else:
            prompt_tokens = estimate_tokens(messages)
            completion_tokens = max(1, (out_chars + 3) // 4)
        usage = ModelUsage(
            provider=route.provider,
            model=route.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=ttft_ms,
            cost_usd=self._gw.cost(route, prompt_tokens, completion_tokens),
            is_byok=route.tier == "byok",
        )
        self.usage.append(usage)
        if self._gw.tracker is not None:
            try:
                await self._gw.tracker.record(usage, session_id=self.session_id)
            except Exception as exc:
                logger.error("failed to record usage (%s)", type(exc).__name__)
