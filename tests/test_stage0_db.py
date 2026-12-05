import asyncio
import json
from pathlib import Path

from backend.core.schemas import AgentEvent, EventType, ExecutionMode, utc_now
from backend.l4_memory.db import Database


async def test_wal_mode_and_idempotent_migrations(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    await db.connect()
    try:
        mode = await db.fetch_one("PRAGMA journal_mode;")
        assert mode is not None
        assert str(mode["journal_mode"]).lower() == "wal"

        await db.migrate()
        versions = await db.fetch_all("SELECT version FROM schema_migrations;")
        assert [v["version"] for v in versions] == [1]
    finally:
        await db.close()


async def test_concurrent_wal_writes_and_reads(tmp_path: Path) -> None:
    db = Database(tmp_path / "stress.db")
    await db.connect()
    try:
        now = utc_now().isoformat()
        await db.execute(
            """
            INSERT INTO sessions (
                session_id, title, workspace, execution_mode, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                "sess_stress",
                "Stress Test",
                "~/OmniDesk_Workspace",
                ExecutionMode.AUTO.value,
                now,
                now,
            ),
        )

        async def write_event(i: int) -> None:
            ev = AgentEvent(
                session_id="sess_stress",
                event_type=EventType.USER_INPUT,
                source_layer="l1_io",
                payload={"index": i},
            )
            await db.execute(
                """
                INSERT INTO events (
                    event_id, session_id, event_type, source_layer, payload_json, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    ev.event_id,
                    ev.session_id,
                    ev.event_type.value,
                    ev.source_layer,
                    json.dumps(ev.payload),
                    ev.timestamp.isoformat(),
                ),
            )

        async def read_count() -> int:
            row = await db.fetch_one("SELECT COUNT(*) AS cnt FROM events;")
            return int(row["cnt"]) if row else 0

        await asyncio.gather(
            *(write_event(i) for i in range(50)),
            *(read_count() for _ in range(20)),
        )

        final_count = await read_count()
        assert final_count == 50
    finally:
        await db.close()