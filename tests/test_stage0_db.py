import asyncio
import sqlite3

import pytest

from backend.core.schemas import (
    AgentEvent,
    EventType,
    ExecutionMode,
    Layer,
    ModelUsage,
    RiskTier,
    ThoughtChunk,
    ToolCall,
)
from backend.l4_memory.db import MIGRATIONS, Database


@pytest.fixture
async def db(tmp_path):
    async with Database(tmp_path / "omnidesk.db") as database:
        yield database


def user_event(session_id: str | None, text: str) -> AgentEvent:
    return AgentEvent(
        type=EventType.USER_INPUT, source=Layer.UI, session_id=session_id, payload={"text": text}
    )


async def test_wal_mode_on_writer_and_readers(db, tmp_path):
    async with db.write() as conn, conn.execute("PRAGMA journal_mode") as cur:
        assert (await cur.fetchone())[0].lower() == "wal"
    row = await db.fetchone("PRAGMA journal_mode")
    assert row[0].lower() == "wal"
    await db.append_event(user_event(None, "hi"))
    assert (tmp_path / "omnidesk.db-wal").exists()


async def test_foreign_keys_and_busy_timeout_enabled(db):
    assert (await db.fetchone("PRAGMA foreign_keys"))[0] == 1
    assert (await db.fetchone("PRAGMA busy_timeout"))[0] == 5000


async def test_migrations_create_tables_and_are_idempotent(tmp_path):
    path = tmp_path / "omnidesk.db"
    for _ in range(3):
        async with Database(path) as database:
            rows = await database.fetchall(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            names = {r["name"] for r in rows}
            assert {"sessions", "events", "usage_ledger", "schema_migrations"} <= names
            assert await database.schema_version() == MIGRATIONS[-1][0]
            count = await database.fetchone("SELECT COUNT(*) FROM schema_migrations")
            assert count[0] == len(MIGRATIONS)


async def test_memory_path_and_bad_reader_count_rejected():
    with pytest.raises(ValueError):
        Database(":memory:")
    with pytest.raises(ValueError):
        Database("x.db", readers=0)


async def test_use_before_connect_raises(tmp_path):
    database = Database(tmp_path / "x.db")
    with pytest.raises(RuntimeError, match="not connected"):
        await database.count_events()


async def test_session_round_trip(db, tmp_path):
    sid = await db.create_session(title="demo", mode=ExecutionMode.MANUAL, workspace=tmp_path)
    session = await db.get_session(sid)
    assert session["title"] == "demo"
    assert session["mode"] == "manual"
    assert session["workspace"] == str(tmp_path)
    assert session["status"] == "active"
    assert await db.get_session("missing") is None


async def test_event_round_trip_through_db(db):
    sid = await db.create_session()
    call = ToolCall(name="shell.run", arguments={"cmd": "dir"}, risk_tier=RiskTier.SENSITIVE)
    events = [
        user_event(sid, "list files — ünïcode ✓"),
        AgentEvent(
            type=EventType.THOUGHT_CHUNK,
            source=Layer.L3_REASONING,
            session_id=sid,
            payload=ThoughtChunk(stream_id="s", index=0, text="hmm"),
        ),
        AgentEvent(
            type=EventType.TOOL_CALL_REQUESTED,
            source=Layer.L3_REASONING,
            session_id=sid,
            correlation_id=call.id,
            payload=call,
        ),
    ]
    seqs = await db.append_events(events)
    assert seqs == sorted(seqs)
    stored = await db.fetch_events(sid)
    assert [s for s, _ in stored] == seqs
    assert [e for _, e in stored] == events
    assert stored[2][1].typed_payload() == call


async def test_fetch_events_filters(db):
    sid = await db.create_session()
    other = await db.create_session()
    await db.append_event(user_event(sid, "a"))
    halt_seq = await db.append_event(
        AgentEvent(
            type=EventType.EMERGENCY_HALT,
            source=Layer.CORE,
            session_id=sid,
            payload={"reason": "hotkey", "triggered_by": "kill_switch"},
        )
    )
    last_seq = await db.append_event(user_event(sid, "b"))
    await db.append_event(user_event(other, "c"))

    halts = await db.fetch_events(sid, types=[EventType.EMERGENCY_HALT])
    assert [s for s, _ in halts] == [halt_seq]
    after = await db.fetch_events(sid, after_seq=halt_seq)
    assert [s for s, _ in after] == [last_seq]
    assert len(await db.fetch_events(sid, limit=2)) == 2
    assert await db.fetch_events(sid, types=[]) == []
    assert await db.count_events(sid) == 3
    assert await db.count_events() == 4


async def test_foreign_key_enforced(db):
    with pytest.raises(sqlite3.IntegrityError):
        await db.append_event(user_event("no-such-session", "x"))
    assert await db.count_events() == 0


async def test_duplicate_event_id_rejected(db):
    event = user_event(None, "once")
    await db.append_event(event)
    with pytest.raises(sqlite3.IntegrityError):
        await db.append_event(event)
    assert await db.count_events() == 1


async def test_failed_write_rolls_back_whole_batch(db):
    batch = [user_event(None, "ok"), user_event("ghost", "bad")]
    with pytest.raises(sqlite3.IntegrityError):
        await db.append_events(batch)
    assert await db.count_events() == 0

    class Boom(Exception):
        pass

    with pytest.raises(Boom):
        async with db.write() as conn:
            await conn.execute(
                "INSERT INTO sessions(id, mode, created_at, updated_at) VALUES ('x','auto','t','t')"
            )
            raise Boom
    assert await db.get_session("x") is None


async def test_reader_connections_are_read_only(db):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        async with db.read() as conn:
            await conn.execute(
                "INSERT INTO sessions(id, mode, created_at, updated_at) VALUES ('x','auto','t','t')"
            )


async def test_usage_ledger(db):
    sid = await db.create_session()
    usage = ModelUsage(
        provider="openrouter",
        model="free-model",
        prompt_tokens=900,
        completion_tokens=100,
        ttft_ms=320.5,
        cost_usd=0.0012,
        is_byok=True,
    )
    row_id = await db.record_usage(usage, session_id=sid)
    row = await db.fetchone("SELECT * FROM usage_ledger WHERE id = ?", (row_id,))
    assert row["session_id"] == sid
    assert (row["prompt_tokens"], row["completion_tokens"]) == (900, 100)
    assert row["ttft_ms"] == pytest.approx(320.5)
    assert row["cost_usd"] == pytest.approx(0.0012)
    assert row["is_byok"] == 1


async def test_concurrent_writers_and_readers(db):
    writers, per_writer, readers, reads_each = 50, 20, 20, 25
    sid = await db.create_session(title="stress")

    async def writer(w: int) -> None:
        for i in range(per_writer):
            await db.append_event(
                AgentEvent(
                    type=EventType.USER_INPUT,
                    source=Layer.UI,
                    session_id=sid,
                    payload={"w": w, "i": i},
                )
            )

    async def reader() -> list[int]:
        seen = []
        for _ in range(reads_each):
            seen.append(await db.count_events(sid))
            await asyncio.sleep(0)
        return seen

    results = await asyncio.wait_for(
        asyncio.gather(*(writer(w) for w in range(writers)), *(reader() for _ in range(readers))),
        timeout=60,
    )

    for counts in results[writers:]:
        assert counts == sorted(counts)
        assert all(0 <= c <= writers * per_writer for c in counts)

    total = writers * per_writer
    stored = await db.fetch_events(sid, limit=total + 1)
    assert len(stored) == total
    seqs = [s for s, _ in stored]
    assert len(set(seqs)) == total
    assert seqs == sorted(seqs)

    per_writer_order: dict[int, list[int]] = {}
    for _, event in stored:
        per_writer_order.setdefault(event.payload["w"], []).append(event.payload["i"])
    assert all(order == list(range(per_writer)) for order in per_writer_order.values())
    assert len(per_writer_order) == writers


async def test_two_instances_share_one_file(tmp_path):
    path = tmp_path / "shared.db"
    async with Database(path) as a, Database(path) as b:
        sid = await a.create_session()

        async def burst(database: Database, tag: str) -> None:
            for i in range(50):
                await database.append_event(user_event(sid, f"{tag}{i}"))

        await asyncio.wait_for(asyncio.gather(burst(a, "a"), burst(b, "b")), timeout=60)
        assert await a.count_events(sid) == 100
        assert await b.count_events(sid) == 100
