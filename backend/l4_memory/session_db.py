from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from backend.core.schemas import (
    AgentEvent,
    EventType,
    ThoughtSteered,
    ToolCall,
    ToolResult,
    new_id,
    utc_now,
)

if TYPE_CHECKING:
    from backend.core.bus import EventBus, Subscription
    from backend.l4_memory.db import Database

RunStatus = Literal["running", "completed", "failed", "halted"]
StepStatus = Literal["started", "done", "interrupted"]

_DATA_URL = re.compile(r"data:image/[a-z+]+;base64,[A-Za-z0-9+/=]{64,}")
_BASE64_FIELD = re.compile(r'("png_base64"\s*:\s*")[A-Za-z0-9+/=]{64,}(")')


def strip_images(text: str) -> str:
    text = _DATA_URL.sub("[image omitted]", text)
    return _BASE64_FIELD.sub(r"\1[omitted]\2", text)


def dump_messages(messages: list[dict[str, Any]]) -> str:
    return strip_images(json.dumps(messages, ensure_ascii=False, default=str))


@dataclass(frozen=True, slots=True)
class Run:
    id: str
    session_id: str | None
    goal: str
    status: RunStatus
    plan_source: str
    skill_id: str | None
    last_step: int
    context: list[dict[str, Any]]
    result_text: str | None
    error: str | None
    folder_id: str | None = None


@dataclass(frozen=True, slots=True)
class Folder:
    id: str
    name: str
    created_at: str


@dataclass(frozen=True, slots=True)
class Checkpoint:
    run_id: str
    step: int
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    status: StepStatus
    result: dict[str, Any] | None
    messages: list[dict[str, Any]] | None


@dataclass(frozen=True, slots=True)
class ThoughtRevision:
    stream_id: str
    revision: int
    cut_offset: int
    kept_prefix: str
    steering_text: str
    strategy: str


class SessionDB:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def create_run(
        self,
        goal: str,
        *,
        context: list[dict[str, Any]],
        session_id: str | None = None,
        plan_source: str = "planner",
        skill_id: str | None = None,
    ) -> str:
        run_id = new_id()
        now = utc_now().isoformat()
        async with self.db.write() as conn:
            await conn.execute(
                "INSERT INTO runs(id, session_id, goal, status, plan_source, skill_id, "
                "context_json, created_at, updated_at) VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?)",
                (run_id, session_id, goal, plan_source, skill_id, dump_messages(context), now, now),
            )
        return run_id

    async def get_run(self, run_id: str) -> Run | None:
        row = await self.db.fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))
        return _run(row) if row else None

    async def list_runs(self, *, status: RunStatus | None = None, limit: int = 50) -> list[Run]:
        if status is None:
            rows = await self.db.fetchall(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            )
        else:
            rows = await self.db.fetchall(
                "SELECT * FROM runs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            )
        return [_run(r) for r in rows]

    async def delete_run(self, run_id: str) -> bool:
        async with self.db.write() as conn:
            cursor = await conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            return cursor.rowcount > 0

    async def set_run_folder(self, run_id: str, folder_id: str | None) -> bool:
        async with self.db.write() as conn:
            cursor = await conn.execute(
                "UPDATE runs SET folder_id = ? WHERE id = ?", (folder_id, run_id)
            )
            return cursor.rowcount > 0

    async def list_folders(self) -> list[Folder]:
        rows = await self.db.fetchall("SELECT * FROM folders ORDER BY created_at")
        return [Folder(id=r["id"], name=r["name"], created_at=r["created_at"]) for r in rows]

    async def get_folder(self, folder_id: str) -> Folder | None:
        row = await self.db.fetchone("SELECT * FROM folders WHERE id = ?", (folder_id,))
        return Folder(id=row["id"], name=row["name"], created_at=row["created_at"]) if row else None

    async def create_folder(self, name: str) -> Folder:
        folder = Folder(id=new_id(), name=name, created_at=utc_now().isoformat())
        async with self.db.write() as conn:
            await conn.execute(
                "INSERT INTO folders (id, name, created_at) VALUES (?, ?, ?)",
                (folder.id, folder.name, folder.created_at),
            )
        return folder

    async def rename_folder(self, folder_id: str, name: str) -> bool:
        async with self.db.write() as conn:
            cursor = await conn.execute(
                "UPDATE folders SET name = ? WHERE id = ?", (name, folder_id)
            )
            return cursor.rowcount > 0

    async def delete_folder(self, folder_id: str) -> bool:
        async with self.db.write() as conn:
            cursor = await conn.execute("DELETE FROM folders WHERE id = ?", (folder_id,))
            return cursor.rowcount > 0

    async def interrupted_runs(self) -> list[Run]:
        return await self.list_runs(status="running")

    async def set_plan_source(self, run_id: str, plan_source: str, skill_id: str | None) -> None:
        async with self.db.write() as conn:
            await conn.execute(
                "UPDATE runs SET plan_source = ?, skill_id = ?, updated_at = ? WHERE id = ?",
                (plan_source, skill_id, utc_now().isoformat(), run_id),
            )

    async def finish_run(
        self,
        run_id: str,
        status: RunStatus,
        *,
        result_text: str | None = None,
        error: str | None = None,
    ) -> None:
        async with self.db.write() as conn:
            await conn.execute(
                "UPDATE runs SET status = ?, result_text = ?, error = ?, updated_at = ? "
                "WHERE id = ?",
                (status, result_text, error, utc_now().isoformat(), run_id),
            )

    async def step_started(
        self,
        run_id: str,
        step: int,
        call: ToolCall,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        now = utc_now().isoformat()
        snapshot = dump_messages(messages) if messages is not None else None
        async with self.db.write() as conn:
            await conn.execute(
                "INSERT INTO checkpoints(run_id, step, call_id, tool_name, arguments, status, "
                "messages_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'started', ?, ?, ?)",
                (run_id, step, call.id, call.name, json.dumps(call.arguments), snapshot, now, now),
            )

    async def step_done(
        self,
        run_id: str,
        step: int,
        result: ToolResult,
        messages: list[dict[str, Any]],
    ) -> None:
        now = utc_now().isoformat()
        payload = strip_images(result.model_dump_json())
        async with self.db.write() as conn:
            cursor = await conn.execute(
                "UPDATE checkpoints SET status = 'done', result_json = ?, messages_json = ?, "
                "updated_at = ? WHERE run_id = ? AND step = ?",
                (payload, dump_messages(messages), now, run_id, step),
            )
            if cursor.rowcount != 1:
                raise LookupError(f"step {step} of run {run_id} was never started")
            await conn.execute(
                "UPDATE runs SET last_step = ?, updated_at = ? WHERE id = ?", (step, now, run_id)
            )

    async def mark_interrupted(self, run_id: str, step: int) -> None:
        async with self.db.write() as conn:
            await conn.execute(
                "UPDATE checkpoints SET status = 'interrupted', updated_at = ? "
                "WHERE run_id = ? AND step = ? AND status = 'started'",
                (utc_now().isoformat(), run_id, step),
            )

    async def checkpoints(self, run_id: str) -> list[Checkpoint]:
        rows = await self.db.fetchall(
            "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY step", (run_id,)
        )
        return [_checkpoint(r) for r in rows]

    async def last_done(self, run_id: str) -> Checkpoint | None:
        row = await self.db.fetchone(
            "SELECT * FROM checkpoints WHERE run_id = ? AND status = 'done' "
            "ORDER BY step DESC LIMIT 1",
            (run_id,),
        )
        return _checkpoint(row) if row else None

    async def record_revision(self, steered: ThoughtSteered, *, session_id: str | None) -> int:
        async with self.db.write() as conn:
            cursor = await conn.execute(
                "SELECT COALESCE(MAX(revision), 0) FROM thought_revisions WHERE stream_id = ?",
                (steered.stream_id,),
            )
            row = await cursor.fetchone()
            revision = int(row[0]) + 1 if row else 1
            await conn.execute(
                "INSERT INTO thought_revisions(stream_id, session_id, revision, cut_offset, "
                "kept_prefix, steering_text, strategy, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    steered.stream_id,
                    session_id,
                    revision,
                    steered.cut_offset,
                    steered.kept_prefix,
                    steered.steering_text,
                    steered.strategy,
                    utc_now().isoformat(),
                ),
            )
        return revision

    async def revisions(self, stream_id: str) -> list[ThoughtRevision]:
        rows = await self.db.fetchall(
            "SELECT * FROM thought_revisions WHERE stream_id = ? ORDER BY revision", (stream_id,)
        )
        return [
            ThoughtRevision(
                stream_id=r["stream_id"],
                revision=int(r["revision"]),
                cut_offset=int(r["cut_offset"]),
                kept_prefix=r["kept_prefix"],
                steering_text=r["steering_text"],
                strategy=r["strategy"],
            )
            for r in rows
        ]

    def attach(self, bus: EventBus) -> Subscription:
        async def on_steer(event: AgentEvent) -> None:
            steered = event.typed_payload()
            assert isinstance(steered, ThoughtSteered)
            await self.record_revision(steered, session_id=event.session_id)

        return bus.subscribe(on_steer, EventType.THOUGHT_STEERED, name="session_db.revisions")


def _run(row: Any) -> Run:
    return Run(
        id=row["id"],
        session_id=row["session_id"],
        goal=row["goal"],
        status=row["status"],
        plan_source=row["plan_source"],
        skill_id=row["skill_id"],
        last_step=int(row["last_step"]),
        context=json.loads(row["context_json"]),
        result_text=row["result_text"],
        error=row["error"],
        folder_id=row["folder_id"],
    )


def _checkpoint(row: Any) -> Checkpoint:
    return Checkpoint(
        run_id=row["run_id"],
        step=int(row["step"]),
        call_id=row["call_id"],
        tool_name=row["tool_name"],
        arguments=json.loads(row["arguments"]),
        status=row["status"],
        result=json.loads(row["result_json"]) if row["result_json"] else None,
        messages=json.loads(row["messages_json"]) if row["messages_json"] else None,
    )
