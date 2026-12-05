from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from backend.core.sandbox import resolve_within
from backend.core.schemas import (
    AgentEvent,
    EventType,
    ExecutionMode,
    Layer,
    ModeChanged,
    utc_now,
)

if TYPE_CHECKING:
    from backend.core.bus import EventBus

logger = logging.getLogger(__name__)

T = TypeVar("T")


class HaltedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class HaltInfo:
    reason: str
    triggered_by: str
    at: datetime
    perf_ns: int


class AgentState:
    def __init__(
        self,
        *,
        workspace_root: str | Path,
        mode: ExecutionMode = ExecutionMode.AUTO,
        session_id: str | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.session_id = session_id
        self._mode = ExecutionMode(mode)
        self._bus = bus
        self._halt = threading.Event()
        self._halt_info: HaltInfo | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._cleanups: dict[int, Callable[[], None]] = {}
        self._cleanup_seq = 0
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def mode(self) -> ExecutionMode:
        return self._mode

    async def set_mode(self, mode: ExecutionMode, *, source: Layer = Layer.CORE) -> bool:
        new_mode = ExecutionMode(mode)
        previous = self._mode
        if new_mode is previous:
            return False
        self._mode = new_mode
        if self._bus is not None:
            await self._bus.publish(
                AgentEvent(
                    type=EventType.MODE_CHANGED,
                    source=source,
                    session_id=self.session_id,
                    payload=ModeChanged(previous=previous, current=new_mode),
                )
            )
        return True

    def ensure_workspace(self) -> Path:
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        return self.workspace_root

    def resolve(self, path: str | Path) -> Path:
        return resolve_within(self.workspace_root, path)

    @property
    def halt_event(self) -> threading.Event:
        return self._halt

    @property
    def halted(self) -> bool:
        return self._halt.is_set()

    @property
    def halt_info(self) -> HaltInfo | None:
        return self._halt_info

    @property
    def active_tasks(self) -> frozenset[asyncio.Task[Any]]:
        with self._lock:
            return frozenset(self._tasks)

    def check_halt(self) -> None:
        if self._halt.is_set():
            info = self._halt_info
            raise HaltedError(info.reason if info else "halted")

    def bind_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._loop = loop or asyncio.get_running_loop()

    def track(self, coro: Coroutine[Any, Any, T], *, name: str | None = None) -> asyncio.Task[T]:
        if self._halt.is_set():
            coro.close()
            self.check_halt()
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        task = loop.create_task(coro, name=name)
        with self._lock:
            self._tasks.add(task)
        task.add_done_callback(self._discard_task)
        return task

    def add_cleanup(self, fn: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            self._cleanup_seq += 1
            key = self._cleanup_seq
            self._cleanups[key] = fn

        def remove() -> None:
            with self._lock:
                self._cleanups.pop(key, None)

        return remove

    def halt(self, reason: str, *, triggered_by: str = "unknown") -> bool:
        with self._lock:
            if self._halt.is_set():
                return False
            self._halt_info = HaltInfo(
                reason=reason,
                triggered_by=triggered_by,
                at=utc_now(),
                perf_ns=time.perf_counter_ns(),
            )
            self._halt.set()
            cleanups = list(self._cleanups.values())
        loop = self._loop
        if loop is not None and not loop.is_closed():
            if _running_loop() is loop:
                self._cancel_tasks()
            else:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(self._cancel_tasks)
        for fn in cleanups:
            try:
                fn()
            except Exception:
                logger.exception("halt cleanup %r failed", fn)
        logger.warning("EMERGENCY HALT (%s) triggered by %s", reason, triggered_by)
        return True

    def reset_halt(self) -> None:
        with self._lock:
            self._halt.clear()
            self._halt_info = None

    async def wait_idle(self) -> None:
        tasks = self.active_tasks
        if tasks:
            await asyncio.wait(tasks)

    def _cancel_tasks(self) -> None:
        for task in self.active_tasks:
            task.cancel()

    def _discard_task(self, task: asyncio.Task[Any]) -> None:
        with self._lock:
            self._tasks.discard(task)


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None
