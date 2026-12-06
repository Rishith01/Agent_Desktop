from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from backend.core.schemas import (
    AgentEvent,
    EventType,
    ExecutionMode,
    Layer,
    RiskTier,
    ToolCall,
    utc_now,
)

if TYPE_CHECKING:
    from backend.core.bus import EventBus
    from backend.core.state import AgentState

logger = logging.getLogger(__name__)


class Decision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"


POLICY: dict[ExecutionMode, dict[RiskTier, Decision]] = {
    ExecutionMode.MANUAL: {
        RiskTier.READ_ONLY: Decision.ALLOW,
        RiskTier.STANDARD: Decision.ASK,
        RiskTier.SENSITIVE: Decision.ASK,
    },
    ExecutionMode.AUTO: {
        RiskTier.READ_ONLY: Decision.ALLOW,
        RiskTier.STANDARD: Decision.ALLOW,
        RiskTier.SENSITIVE: Decision.ASK,
    },
    ExecutionMode.AUTONOMOUS: {
        RiskTier.READ_ONLY: Decision.ALLOW,
        RiskTier.STANDARD: Decision.ALLOW,
        RiskTier.SENSITIVE: Decision.ALLOW,
    },
}


def policy(mode: ExecutionMode, tier: RiskTier) -> Decision:
    return POLICY[ExecutionMode(mode)][RiskTier(tier)]


@dataclass(frozen=True, slots=True)
class PermissionOutcome:
    approved: bool
    decided_by: str
    waited_ms: float = 0.0


@dataclass(slots=True)
class PendingApproval:
    call: ToolCall
    session_id: str | None
    summary: str | None
    requested_at: datetime
    future: asyncio.Future[tuple[bool, str]]


class PermissionGate:
    def __init__(
        self,
        state: AgentState,
        *,
        bus: EventBus | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self._state = state
        self._bus = bus
        self.timeout_s = timeout_s
        self._pending: dict[str, PendingApproval] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        state.add_cleanup(self._on_halt)

    @property
    def pending(self) -> list[PendingApproval]:
        return list(self._pending.values())

    async def request(
        self,
        call: ToolCall,
        *,
        session_id: str | None = None,
        summary: str | None = None,
    ) -> PermissionOutcome:
        self._loop = asyncio.get_running_loop()
        if self._state.halted:
            return await self._finish(call, session_id, False, "halt", 0.0)
        if policy(self._state.mode, call.risk_tier) is Decision.ALLOW:
            return await self._finish(call, session_id, True, "policy", 0.0)

        future: asyncio.Future[tuple[bool, str]] = self._loop.create_future()
        self._pending[call.id] = PendingApproval(call, session_id, summary, utc_now(), future)
        started = time.perf_counter()
        await self._publish(
            EventType.PERMISSION_REQUESTED,
            session_id,
            call.id,
            {
                "call": call.model_dump(mode="json"),
                "mode": self._state.mode.value,
                "summary": summary,
                "timeout_s": self.timeout_s,
            },
        )
        try:
            approved, decided_by = await asyncio.wait_for(asyncio.shield(future), self.timeout_s)
        except TimeoutError:
            waited = (time.perf_counter() - started) * 1000
            await self._publish(
                EventType.PERMISSION_TIMEOUT,
                session_id,
                call.id,
                {"call_id": call.id, "timeout_s": self.timeout_s},
            )
            return await self._finish(call, session_id, False, "timeout", waited)
        finally:
            self._pending.pop(call.id, None)
            if not future.done():
                future.cancel()
        waited = (time.perf_counter() - started) * 1000
        return await self._finish(call, session_id, approved, decided_by, waited)

    def resolve(self, call_id: str, approved: bool, *, by: str = "user") -> bool:
        pending = self._pending.get(call_id)
        if pending is None or pending.future.done():
            return False
        pending.future.set_result((bool(approved), by))
        return True

    def resolve_threadsafe(self, call_id: str, approved: bool, *, by: str = "user") -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            raise RuntimeError("permission gate is not running")
        loop.call_soon_threadsafe(lambda: self.resolve(call_id, approved, by=by))

    def deny_all(self, reason: str = "cancelled") -> int:
        denied = 0
        for pending in list(self._pending.values()):
            if not pending.future.done():
                pending.future.set_result((False, reason))
                denied += 1
        return denied

    def _on_halt(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self.deny_all, "halt")

    async def _finish(
        self,
        call: ToolCall,
        session_id: str | None,
        approved: bool,
        decided_by: str,
        waited_ms: float,
    ) -> PermissionOutcome:
        await self._publish(
            EventType.PERMISSION_GRANTED if approved else EventType.PERMISSION_DENIED,
            session_id,
            call.id,
            {"call_id": call.id, "tool": call.name, "decided_by": decided_by},
        )
        return PermissionOutcome(approved=approved, decided_by=decided_by, waited_ms=waited_ms)

    async def _publish(
        self,
        event_type: EventType,
        session_id: str | None,
        correlation_id: str,
        payload: dict[str, Any],
    ) -> None:
        if self._bus is None:
            return
        await self._bus.publish(
            AgentEvent(
                type=event_type,
                source=Layer.L6_VERIFICATION,
                session_id=session_id,
                correlation_id=correlation_id,
                payload=payload,
            )
        )
