from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from backend.core.schemas import AgentEvent, EventType, Layer

if TYPE_CHECKING:
    from backend.core.bus import EventBus

COORDINATE_KEYS = frozenset({"x", "y"})


class LoopDetectedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class LoopVerdict:
    looping: bool
    signature: str
    repeats: int
    reason: str | None = None


class LoopDetector:
    def __init__(
        self,
        *,
        strikes: int = 3,
        hard_limit: int = 8,
        max_cycle: int = 3,
        history: int = 24,
        quantum: int = 10,
        bus: EventBus | None = None,
    ) -> None:
        if strikes < 2 or hard_limit < strikes or max_cycle < 2:
            raise ValueError("invalid loop detector limits")
        self.strikes = strikes
        self.hard_limit = hard_limit
        self.max_cycle = max_cycle
        self.quantum = quantum
        self.bus = bus
        self._history: deque[tuple[str, bool | None]] = deque(maxlen=max(history, hard_limit))
        self._blocked: set[str] = set()

    def signature(self, name: str, args: Mapping[str, Any]) -> str:
        canonical: dict[str, Any] = {}
        for key, value in sorted(args.items()):
            if value is None:
                continue
            if key in COORDINATE_KEYS and isinstance(value, int | float):
                value = round(value / self.quantum) * self.quantum
            elif isinstance(value, str):
                value = " ".join(value.casefold().split())
            canonical[key] = value
        return f"{name}:{json.dumps(canonical, sort_keys=True, default=str)}"

    def is_blocked(self, name: str, args: Mapping[str, Any]) -> bool:
        return self.signature(name, args) in self._blocked

    def reset(self) -> None:
        self._history.clear()
        self._blocked.clear()

    async def record(
        self,
        name: str,
        args: Mapping[str, Any],
        *,
        changed: bool | None,
        session_id: str | None = None,
        correlation_id: str | None = None,
    ) -> LoopVerdict:
        sig = self.signature(name, args)
        self._history.append((sig, changed))
        verdict = self._evaluate(sig)
        if verdict.looping:
            history = [s for s, _ in self._history]
            cycle = verdict.repeats if verdict.reason and "cycle" in verdict.reason else 1
            self._blocked.update(history[-cycle:] if cycle > 1 else [sig])
            await self._publish(verdict, session_id, correlation_id)
        elif changed is True:
            self._blocked.clear()
        return verdict

    def _evaluate(self, sig: str) -> LoopVerdict:
        items = list(self._history)
        run = 0
        silent = 0
        for s, changed in reversed(items):
            if s != sig:
                break
            run += 1
            if changed is False and silent == run - 1:
                silent += 1
        if silent >= self.strikes:
            return LoopVerdict(True, sig, silent, f"same action failed {silent} times in a row")
        if run >= self.hard_limit:
            return LoopVerdict(True, sig, run, f"same action repeated {run} times")
        sigs = [s for s, _ in items]
        for length in range(2, self.max_cycle + 1):
            window = length * self.strikes
            if len(sigs) < window:
                continue
            tail = sigs[-window:]
            pattern = tail[:length]
            if len(set(pattern)) > 1 and all(tail[i] == pattern[i % length] for i in range(window)):
                return LoopVerdict(
                    True, sig, length, f"cycle of {length} actions repeated {self.strikes} times"
                )
        return LoopVerdict(False, sig, run)

    async def _publish(
        self, verdict: LoopVerdict, session_id: str | None, correlation_id: str | None
    ) -> None:
        if self.bus is None:
            return
        await self.bus.publish(
            AgentEvent(
                type=EventType.LOOP_DETECTED,
                source=Layer.L6_VERIFICATION,
                session_id=session_id,
                correlation_id=correlation_id,
                payload={
                    "signature": verdict.signature,
                    "repeats": verdict.repeats,
                    "reason": verdict.reason,
                },
            )
        )
