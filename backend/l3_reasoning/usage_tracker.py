from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, tzinfo
from typing import TYPE_CHECKING

from backend.core.schemas import AgentEvent, EventType, Layer, ModelUsage, utc_now

if TYPE_CHECKING:
    from backend.core.bus import EventBus
    from backend.l4_memory.db import Database


class BudgetExceededError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class UsageTotals:
    calls: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class UsageTracker:
    def __init__(
        self,
        db: Database,
        *,
        daily_budget_usd: float | None = None,
        bus: EventBus | None = None,
        tz: tzinfo | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if daily_budget_usd is not None and daily_budget_usd < 0:
            raise ValueError("daily_budget_usd must be >= 0")
        self._db = db
        self._bus = bus
        self._tz = tz or datetime.now().astimezone().tzinfo or UTC
        self._clock = clock
        self._alerted_day: date | None = None
        self._lock = asyncio.Lock()
        self.daily_budget_usd = daily_budget_usd

    def day_start(self) -> datetime:
        local = self._clock().astimezone(self._tz)
        start = local.replace(hour=0, minute=0, second=0, microsecond=0)
        return start.astimezone(UTC)

    async def totals(
        self, *, since: datetime | None = None, session_id: str | None = None
    ) -> UsageTotals:
        clauses: list[str] = []
        params: list[object] = []
        if since is not None:
            clauses.append("julianday(created_at) >= julianday(?)")
            params.append(since.astimezone(UTC).isoformat())
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        row = await self._db.fetchone(
            "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), "
            "COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost_usd), 0) "
            f"FROM usage_ledger {where}",
            params,
        )
        assert row is not None
        return UsageTotals(int(row[0]), int(row[1]), int(row[2]), float(row[3]))

    async def spent_today(self) -> float:
        return (await self.totals(since=self.day_start())).cost_usd

    async def remaining_today(self) -> float | None:
        if self.daily_budget_usd is None:
            return None
        return max(0.0, self.daily_budget_usd - await self.spent_today())

    async def ensure_within_budget(self, estimated_cost_usd: float = 0.0) -> None:
        if self.daily_budget_usd is None:
            return
        spent = await self.spent_today()
        if spent >= self.daily_budget_usd or spent + estimated_cost_usd > self.daily_budget_usd:
            raise BudgetExceededError(
                f"daily budget ${self.daily_budget_usd:.4f} reached (spent ${spent:.4f})"
            )

    async def record(self, usage: ModelUsage, *, session_id: str | None = None) -> int:
        async with self._lock:
            row_id = await self._db.record_usage(usage, session_id=session_id)
            if self._bus is None:
                return row_id
            await self._bus.publish(
                AgentEvent(
                    type=EventType.USAGE_RECORDED,
                    source=Layer.L3_REASONING,
                    session_id=session_id,
                    payload=usage,
                )
            )
            if self.daily_budget_usd is None:
                return row_id
            today = self._clock().astimezone(self._tz).date()
            spent = await self.spent_today()
            if spent >= self.daily_budget_usd and self._alerted_day != today:
                self._alerted_day = today
                await self._bus.publish(
                    AgentEvent(
                        type=EventType.BUDGET_EXCEEDED,
                        source=Layer.L3_REASONING,
                        session_id=session_id,
                        payload={"spent_usd": spent, "budget_usd": self.daily_budget_usd},
                    )
                )
            return row_id
