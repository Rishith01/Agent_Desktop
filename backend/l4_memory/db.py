from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import aiosqlite

from backend.core.schemas import AgentEvent, EventType, ExecutionMode, ModelUsage, new_id, utc_now

MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (
        1,
        (
            """
            CREATE TABLE sessions (
                id          TEXT PRIMARY KEY,
                title       TEXT NOT NULL DEFAULT '',
                mode        TEXT NOT NULL,
                workspace   TEXT,
                status      TEXT NOT NULL DEFAULT 'active',
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE events (
                seq             INTEGER PRIMARY KEY AUTOINCREMENT,
                id              TEXT NOT NULL UNIQUE,
                session_id      TEXT REFERENCES sessions(id) ON DELETE CASCADE,
                type            TEXT NOT NULL,
                source          TEXT NOT NULL,
                correlation_id  TEXT,
                timestamp       TEXT NOT NULL,
                payload         TEXT NOT NULL
            )
            """,
            "CREATE INDEX idx_events_session_seq ON events(session_id, seq)",
            "CREATE INDEX idx_events_type ON events(type)",
            "CREATE INDEX idx_events_correlation ON events(correlation_id)",
            """
            CREATE TABLE usage_ledger (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id         TEXT REFERENCES sessions(id) ON DELETE SET NULL,
                provider           TEXT NOT NULL,
                model              TEXT NOT NULL,
                prompt_tokens      INTEGER NOT NULL CHECK (prompt_tokens >= 0),
                completion_tokens  INTEGER NOT NULL CHECK (completion_tokens >= 0),
                ttft_ms            REAL,
                cost_usd           REAL NOT NULL DEFAULT 0 CHECK (cost_usd >= 0),
                is_byok            INTEGER NOT NULL DEFAULT 0,
                created_at         TEXT NOT NULL
            )
            """,
            "CREATE INDEX idx_usage_created ON usage_ledger(created_at)",
            "CREATE INDEX idx_usage_session ON usage_ledger(session_id)",
        ),
    ),
    (
        2,
        (
            """
            CREATE TABLE dead_letters (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id    TEXT NOT NULL,
                event_type  TEXT NOT NULL,
                subscriber  TEXT NOT NULL,
                error_type  TEXT NOT NULL,
                error       TEXT NOT NULL,
                event_json  TEXT NOT NULL,
                created_at  TEXT NOT NULL
            )
            """,
            "CREATE INDEX idx_dead_letters_created ON dead_letters(created_at)",
        ),
    ),
    (
        3,
        (
            """
            CREATE TABLE runs (
                id            TEXT PRIMARY KEY,
                session_id    TEXT REFERENCES sessions(id) ON DELETE SET NULL,
                goal          TEXT NOT NULL,
                status        TEXT NOT NULL,
                plan_source   TEXT NOT NULL DEFAULT 'planner',
                skill_id      TEXT,
                last_step     INTEGER NOT NULL DEFAULT 0,
                context_json  TEXT NOT NULL,
                result_text   TEXT,
                error         TEXT,
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL
            )
            """,
            "CREATE INDEX idx_runs_status ON runs(status)",
            """
            CREATE TABLE checkpoints (
                run_id         TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                step           INTEGER NOT NULL CHECK (step >= 1),
                call_id        TEXT NOT NULL,
                tool_name      TEXT NOT NULL,
                arguments      TEXT NOT NULL,
                status         TEXT NOT NULL,
                result_json    TEXT,
                messages_json  TEXT,
                created_at     TEXT NOT NULL,
                updated_at     TEXT NOT NULL,
                PRIMARY KEY (run_id, step)
            )
            """,
            """
            CREATE TABLE thought_revisions (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                stream_id      TEXT NOT NULL,
                session_id     TEXT,
                revision       INTEGER NOT NULL,
                cut_offset     INTEGER NOT NULL,
                kept_prefix    TEXT NOT NULL,
                steering_text  TEXT NOT NULL,
                strategy       TEXT NOT NULL,
                created_at     TEXT NOT NULL,
                UNIQUE (stream_id, revision)
            )
            """,
            """
            CREATE TABLE skills (
                id             TEXT PRIMARY KEY,
                goal_template  TEXT NOT NULL,
                slots_json     TEXT NOT NULL,
                steps_json     TEXT NOT NULL,
                source         TEXT NOT NULL,
                uses           INTEGER NOT NULL DEFAULT 0,
                failures       INTEGER NOT NULL DEFAULT 0,
                enabled        INTEGER NOT NULL DEFAULT 1,
                created_at     TEXT NOT NULL,
                updated_at     TEXT NOT NULL
            )
            """,
            "CREATE UNIQUE INDEX idx_skills_template ON skills(goal_template)",
        ),
    ),
    (
        4,
        (
            """
            CREATE TABLE folders (
                id             TEXT PRIMARY KEY,
                name           TEXT NOT NULL,
                created_at     TEXT NOT NULL
            )
            """,
            "ALTER TABLE runs ADD COLUMN folder_id TEXT REFERENCES folders(id) ON DELETE SET NULL",
            "CREATE INDEX idx_runs_folder ON runs(folder_id)",
        ),
    ),
)


class Database:
    def __init__(
        self,
        path: str | Path,
        *,
        readers: int = 4,
        busy_timeout_ms: int = 5000,
    ) -> None:
        if str(path) == ":memory:":
            raise ValueError("WAL mode requires a file-backed database")
        if readers < 1:
            raise ValueError("readers must be >= 1")
        self.path = Path(path)
        self._reader_count = readers
        self._busy_timeout_ms = busy_timeout_ms
        self._writer: aiosqlite.Connection | None = None
        self._readers: asyncio.Queue[aiosqlite.Connection] = asyncio.Queue()
        self._reader_conns: list[aiosqlite.Connection] = []
        self._write_lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        return await self.connect()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    @property
    def is_connected(self) -> bool:
        return self._writer is not None

    async def connect(self) -> Self:
        if self._writer is not None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = await self._open(readonly=False)
        try:
            cursor = await self._writer.execute("PRAGMA journal_mode=WAL")
            row = await cursor.fetchone()
            if row is None or str(row[0]).lower() != "wal":
                raise RuntimeError(f"could not enable WAL mode on {self.path}")
            await self._migrate()
            for _ in range(self._reader_count):
                conn = await self._open(readonly=True)
                self._reader_conns.append(conn)
                self._readers.put_nowait(conn)
        except BaseException:
            await self.close()
            raise
        return self

    async def close(self) -> None:
        for conn in self._reader_conns:
            await conn.close()
        self._reader_conns.clear()
        self._readers = asyncio.Queue()
        if self._writer is not None:
            await self._writer.close()
            self._writer = None

    async def _open(self, *, readonly: bool) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(
            self.path,
            isolation_level=None,
            timeout=self._busy_timeout_ms / 1000,
        )
        conn.row_factory = aiosqlite.Row
        await conn.execute(f"PRAGMA busy_timeout={int(self._busy_timeout_ms)}")
        await conn.execute("PRAGMA foreign_keys=ON")
        await conn.execute("PRAGMA synchronous=NORMAL")
        if readonly:
            await conn.execute("PRAGMA query_only=ON")
        return conn

    def _require_writer(self) -> aiosqlite.Connection:
        if self._writer is None:
            raise RuntimeError("database is not connected")
        return self._writer

    @asynccontextmanager
    async def write(self) -> AsyncIterator[aiosqlite.Connection]:
        conn = self._require_writer()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                await conn.execute("ROLLBACK")
                raise
            await conn.execute("COMMIT")

    @asynccontextmanager
    async def read(self) -> AsyncIterator[aiosqlite.Connection]:
        self._require_writer()
        conn = await self._readers.get()
        try:
            yield conn
        finally:
            self._readers.put_nowait(conn)

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[aiosqlite.Row]:
        async with self.read() as conn, conn.execute(sql, params) as cursor:
            return list(await cursor.fetchall())

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> aiosqlite.Row | None:
        async with self.read() as conn, conn.execute(sql, params) as cursor:
            return await cursor.fetchone()

    async def _migrate(self) -> None:
        conn = self._require_writer()
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        for version, statements in MIGRATIONS:
            async with self.write() as tx:
                cursor = await tx.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = ?", (version,)
                )
                if await cursor.fetchone() is not None:
                    continue
                for statement in statements:
                    await tx.execute(statement)
                await tx.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (version, utc_now().isoformat()),
                )

    async def schema_version(self) -> int:
        row = await self.fetchone("SELECT COALESCE(MAX(version), 0) FROM schema_migrations")
        return int(row[0]) if row else 0

    async def create_session(
        self,
        *,
        session_id: str | None = None,
        title: str = "",
        mode: ExecutionMode = ExecutionMode.AUTO,
        workspace: str | Path | None = None,
    ) -> str:
        sid = session_id or new_id()
        now = utc_now().isoformat()
        async with self.write() as conn:
            await conn.execute(
                "INSERT INTO sessions(id, title, mode, workspace, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (sid, title, ExecutionMode(mode).value, _opt_str(workspace), now, now),
            )
        return sid

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        row = await self.fetchone("SELECT * FROM sessions WHERE id = ?", (session_id,))
        return dict(row) if row else None

    async def append_event(self, event: AgentEvent) -> int:
        return (await self.append_events([event]))[0]

    async def append_events(self, events: Iterable[AgentEvent]) -> list[int]:
        seqs: list[int] = []
        async with self.write() as conn:
            for event in events:
                cursor = await conn.execute(
                    "INSERT INTO events(id, session_id, type, source, correlation_id, "
                    "timestamp, payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    _event_row(event),
                )
                seqs.append(int(cursor.lastrowid))
        return seqs

    async def fetch_events(
        self,
        session_id: str | None = None,
        *,
        after_seq: int = 0,
        types: Iterable[EventType] | None = None,
        limit: int = 1000,
    ) -> list[tuple[int, AgentEvent]]:
        clauses = ["seq > ?"]
        params: list[Any] = [after_seq]
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if types is not None:
            type_values = [EventType(t).value for t in types]
            if not type_values:
                return []
            clauses.append(f"type IN ({','.join('?' * len(type_values))})")
            params.extend(type_values)
        params.append(limit)
        rows = await self.fetchall(
            f"SELECT * FROM events WHERE {' AND '.join(clauses)} ORDER BY seq LIMIT ?",
            params,
        )
        return [(int(row["seq"]), _row_event(row)) for row in rows]

    async def count_events(self, session_id: str | None = None) -> int:
        if session_id is None:
            row = await self.fetchone("SELECT COUNT(*) FROM events")
        else:
            row = await self.fetchone(
                "SELECT COUNT(*) FROM events WHERE session_id = ?", (session_id,)
            )
        return int(row[0]) if row else 0

    async def record_usage(self, usage: ModelUsage, *, session_id: str | None = None) -> int:
        async with self.write() as conn:
            cursor = await conn.execute(
                "INSERT INTO usage_ledger(session_id, provider, model, prompt_tokens, "
                "completion_tokens, ttft_ms, cost_usd, is_byok, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    usage.provider,
                    usage.model,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.ttft_ms,
                    usage.cost_usd,
                    int(usage.is_byok),
                    utc_now().isoformat(),
                ),
            )
            return int(cursor.lastrowid)

    async def record_dead_letter(
        self, event: AgentEvent, *, subscriber: str, error_type: str, error: str
    ) -> int:
        async with self.write() as conn:
            cursor = await conn.execute(
                "INSERT INTO dead_letters(event_id, event_type, subscriber, error_type, error, "
                "event_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    event.id,
                    event.type.value,
                    subscriber,
                    error_type,
                    error,
                    event.model_dump_json(),
                    utc_now().isoformat(),
                ),
            )
            return int(cursor.lastrowid)


def _opt_str(value: str | Path | None) -> str | None:
    return None if value is None else str(value)


def _event_row(event: AgentEvent) -> tuple[Any, ...]:
    return (
        event.id,
        event.session_id,
        event.type.value,
        event.source.value,
        event.correlation_id,
        event.timestamp.isoformat(),
        json.dumps(event.payload, separators=(",", ":"), ensure_ascii=False),
    )


def _row_event(row: aiosqlite.Row) -> AgentEvent:
    return AgentEvent(
        id=row["id"],
        type=row["type"],
        source=row["source"],
        session_id=row["session_id"],
        correlation_id=row["correlation_id"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        payload=json.loads(row["payload"]),
    )
