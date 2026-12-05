from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from types import TracebackType
from typing import TYPE_CHECKING, Self

from backend.core.schemas import AgentEvent, EventType, utc_now

if TYPE_CHECKING:
    from backend.l4_memory.db import Database

logger = logging.getLogger(__name__)

Handler = Callable[[AgentEvent], Awaitable[None] | None]


class BusOverflowError(RuntimeError):
    pass


class HandlerCancelledError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class DeadLetter:
    event: AgentEvent
    subscriber: str
    error_type: str
    error: str
    at: datetime


@dataclass(eq=False)
class Subscription:
    name: str
    handler: Handler
    types: frozenset[EventType] | None
    queue: asyncio.Queue[AgentEvent]
    task: asyncio.Task[None] | None = field(default=None, repr=False)

    def accepts(self, event: AgentEvent) -> bool:
        return self.types is None or event.type in self.types


class EventBus:
    def __init__(
        self,
        *,
        db: Database | None = None,
        handler_timeout_s: float | None = 30.0,
        queue_maxsize: int = 10_000,
        dead_letter_limit: int = 1_000,
        ephemeral: Iterable[EventType] = (),
    ) -> None:
        self._db = db
        self._handler_timeout_s = handler_timeout_s
        self._queue_maxsize = queue_maxsize
        self._dead_letters: deque[DeadLetter] = deque(maxlen=dead_letter_limit)
        self._ephemeral = frozenset(EventType(t) for t in ephemeral)
        self._subs: list[Subscription] = []
        self._publish_lock = asyncio.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running = False
        self._closed = False

    async def __aenter__(self) -> Self:
        return await self.start()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def dead_letters(self) -> list[DeadLetter]:
        return list(self._dead_letters)

    @property
    def subscriptions(self) -> list[Subscription]:
        return list(self._subs)

    async def start(self) -> Self:
        if self._closed:
            raise RuntimeError("bus is closed")
        if self._running:
            return self
        self._loop = asyncio.get_running_loop()
        self._running = True
        for sub in self._subs:
            self._spawn(sub)
        return self

    async def close(self, *, drain_timeout_s: float | None = 5.0) -> None:
        if self._closed:
            return
        if self._running and drain_timeout_s:
            try:
                await asyncio.wait_for(self.wait_idle(), drain_timeout_s)
            except TimeoutError:
                logger.warning("event bus closed before all subscribers drained")
        self._closed = True
        self._running = False
        tasks = [sub.task for sub in self._subs if sub.task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for sub in self._subs:
            sub.task = None

    def subscribe(
        self, handler: Handler, *types: EventType, name: str | None = None
    ) -> Subscription:
        if self._closed:
            raise RuntimeError("bus is closed")
        sub = Subscription(
            name=name or _handler_name(handler),
            handler=handler,
            types=frozenset(EventType(t) for t in types) or None,
            queue=asyncio.Queue(maxsize=self._queue_maxsize),
        )
        self._subs.append(sub)
        if self._running:
            self._spawn(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)
        if sub.task is not None:
            sub.task.cancel()
            sub.task = None

    async def publish(self, event: AgentEvent) -> int:
        if not isinstance(event, AgentEvent):
            raise TypeError(f"expected AgentEvent, got {type(event).__name__}")
        if self._closed:
            raise RuntimeError("bus is closed")
        async with self._publish_lock:
            if self._db is not None and event.type not in self._ephemeral:
                try:
                    await self._db.append_event(event)
                except Exception as exc:
                    await self._dead_letter(event, "persistence", exc)
            delivered = 0
            for sub in list(self._subs):
                if not sub.accepts(event):
                    continue
                try:
                    sub.queue.put_nowait(event)
                    delivered += 1
                except asyncio.QueueFull:
                    await self._dead_letter(
                        event,
                        sub.name,
                        BusOverflowError(f"subscriber queue full ({self._queue_maxsize})"),
                    )
            return delivered

    def publish_threadsafe(self, event: AgentEvent) -> concurrent.futures.Future[int]:
        if self._loop is None or not self._running:
            raise RuntimeError("bus is not running")
        return asyncio.run_coroutine_threadsafe(self.publish(event), self._loop)

    async def wait_idle(self) -> None:
        await asyncio.gather(*(sub.queue.join() for sub in self._subs if sub.task is not None))

    def _spawn(self, sub: Subscription) -> None:
        sub.task = asyncio.get_running_loop().create_task(self._worker(sub), name=f"bus:{sub.name}")

    async def _worker(self, sub: Subscription) -> None:
        current = asyncio.current_task()
        while True:
            event = await sub.queue.get()
            try:
                async with asyncio.timeout(self._handler_timeout_s):
                    result = sub.handler(event)
                    if inspect.isawaitable(result):
                        await result
            except asyncio.CancelledError:
                if current is not None and current.cancelling():
                    raise
                await self._dead_letter(
                    event, sub.name, HandlerCancelledError("handler raised CancelledError")
                )
            except Exception as exc:
                await self._dead_letter(event, sub.name, exc)
            finally:
                sub.queue.task_done()

    async def _dead_letter(self, event: AgentEvent, subscriber: str, exc: BaseException) -> None:
        letter = DeadLetter(
            event=event,
            subscriber=subscriber,
            error_type=type(exc).__name__,
            error=str(exc) or repr(exc),
            at=utc_now(),
        )
        self._dead_letters.append(letter)
        logger.error(
            "dead letter subscriber=%s event=%s id=%s error=%s: %s",
            subscriber,
            event.type.value,
            event.id,
            letter.error_type,
            letter.error,
            exc_info=exc,
        )
        if self._db is not None and self._db.is_connected:
            try:
                await self._db.record_dead_letter(
                    event,
                    subscriber=subscriber,
                    error_type=letter.error_type,
                    error=letter.error,
                )
            except Exception:
                logger.exception("failed to persist dead letter for event %s", event.id)


def _handler_name(handler: Handler) -> str:
    return getattr(handler, "__qualname__", None) or repr(handler)
