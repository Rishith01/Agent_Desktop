import asyncio
import threading

import pytest

from backend.core.bus import EventBus
from backend.core.schemas import AgentEvent, EventType, Layer
from backend.l4_memory.db import Database


def make_event(i: int = 0, event_type: EventType = EventType.USER_INPUT) -> AgentEvent:
    payload = {"i": i} if event_type is EventType.USER_INPUT else {}
    return AgentEvent(type=event_type, source=Layer.UI, payload=payload)


@pytest.fixture
async def bus():
    async with EventBus(handler_timeout_s=2.0) as event_bus:
        yield event_bus


async def test_crashing_and_slow_subscribers_do_not_block_others(bus):
    received: list[int] = []
    slow_done: list[int] = []
    all_fast = asyncio.Event()

    def crashing(event: AgentEvent) -> None:
        raise ValueError(f"boom {event.payload['i']}")

    async def slow(event: AgentEvent) -> None:
        await asyncio.sleep(0.05)
        slow_done.append(event.payload["i"])

    async def fast(event: AgentEvent) -> None:
        received.append(event.payload["i"])
        if len(received) == 10:
            all_fast.set()

    bus.subscribe(crashing, name="crashing")
    bus.subscribe(slow, name="slow")
    bus.subscribe(fast, name="fast")

    for i in range(10):
        assert await bus.publish(make_event(i)) == 3

    await asyncio.wait_for(all_fast.wait(), timeout=0.2)
    assert received == list(range(10))
    assert len(slow_done) < 10

    await asyncio.wait_for(bus.wait_idle(), timeout=5)
    assert slow_done == list(range(10))
    letters = bus.dead_letters
    assert [d.subscriber for d in letters] == ["crashing"] * 10
    assert {d.error_type for d in letters} == {"ValueError"}
    assert letters[3].error == "boom 3"


async def test_handler_timeout_goes_to_dead_letters():
    async with EventBus(handler_timeout_s=0.05) as bus:
        got: list[int] = []

        async def hangs(event: AgentEvent) -> None:
            await asyncio.sleep(10)

        bus.subscribe(hangs, name="hangs")
        bus.subscribe(lambda e: got.append(e.payload["i"]), name="ok")
        await bus.publish(make_event(1))
        await bus.publish(make_event(2))
        await asyncio.wait_for(bus.wait_idle(), timeout=2)
        assert got == [1, 2]
        assert [d.error_type for d in bus.dead_letters] == ["TimeoutError", "TimeoutError"]


async def test_handler_raising_cancelled_does_not_kill_worker(bus):
    seen: list[int] = []

    async def flaky(event: AgentEvent) -> None:
        if event.payload["i"] == 0:
            raise asyncio.CancelledError
        seen.append(event.payload["i"])

    sub = bus.subscribe(flaky, name="flaky")
    await bus.publish(make_event(0))
    await bus.publish(make_event(1))
    await asyncio.wait_for(bus.wait_idle(), timeout=2)
    assert seen == [1]
    assert sub.task is not None and not sub.task.done()
    assert bus.dead_letters[0].error_type == "HandlerCancelledError"


async def test_type_filtering_and_unsubscribe(bus):
    halts: list[EventType] = []
    everything: list[EventType] = []
    sub = bus.subscribe(lambda e: halts.append(e.type), EventType.EMERGENCY_HALT)
    bus.subscribe(lambda e: everything.append(e.type))

    halt = AgentEvent(
        type=EventType.EMERGENCY_HALT,
        source=Layer.CORE,
        payload={"reason": "x", "triggered_by": "y"},
    )
    await bus.publish(make_event())
    await bus.publish(halt)
    await bus.wait_idle()
    assert halts == [EventType.EMERGENCY_HALT]
    assert everything == [EventType.USER_INPUT, EventType.EMERGENCY_HALT]

    bus.unsubscribe(sub)
    assert await bus.publish(halt) == 1


async def test_per_subscriber_order_preserved_under_concurrent_publishers(bus):
    got: list[tuple[int, int]] = []
    bus.subscribe(lambda e: got.append((e.payload["p"], e.payload["i"])))

    async def publisher(p: int) -> None:
        for i in range(50):
            await bus.publish(
                AgentEvent(type=EventType.USER_INPUT, source=Layer.UI, payload={"p": p, "i": i})
            )

    await asyncio.gather(*(publisher(p) for p in range(5)))
    await bus.wait_idle()
    assert len(got) == 250
    for p in range(5):
        assert [i for q, i in got if q == p] == list(range(50))


async def test_subscribers_registered_before_start_receive_backlog():
    bus = EventBus()
    got: list[int] = []
    bus.subscribe(lambda e: got.append(e.payload["i"]))
    await bus.publish(make_event(7))
    await bus.start()
    await bus.wait_idle()
    await bus.close()
    assert got == [7]
    with pytest.raises(RuntimeError):
        await bus.publish(make_event())


async def test_queue_overflow_is_dead_lettered():
    async with EventBus(queue_maxsize=2) as bus:
        gate = asyncio.Event()

        async def blocked(event: AgentEvent) -> None:
            await gate.wait()

        bus.subscribe(blocked, name="blocked")
        delivered = 0
        for i in range(5):
            delivered += await bus.publish(make_event(i))
        assert delivered <= 3
        assert [d.error_type for d in bus.dead_letters] == ["BusOverflowError"] * (5 - delivered)
        gate.set()
        await bus.wait_idle()


async def test_publish_threadsafe(bus):
    got: list[int] = []
    bus.subscribe(lambda e: got.append(e.payload["i"]))
    results: list[int] = []

    def from_thread() -> None:
        results.append(bus.publish_threadsafe(make_event(42)).result(timeout=2))

    thread = threading.Thread(target=from_thread)
    thread.start()
    await asyncio.to_thread(thread.join)
    await bus.wait_idle()
    assert results == [1]
    assert got == [42]


async def test_publish_rejects_non_events(bus):
    with pytest.raises(TypeError):
        await bus.publish({"type": "user_input"})


async def test_events_and_dead_letters_persisted(tmp_path):
    async with Database(tmp_path / "bus.db") as db:
        async with EventBus(db=db, ephemeral=[EventType.THOUGHT_CHUNK]) as bus:

            def explode(event: AgentEvent) -> None:
                raise RuntimeError("nope")

            bus.subscribe(explode, name="explode")
            await bus.publish(make_event(1))
            await bus.publish(
                AgentEvent(
                    type=EventType.THOUGHT_CHUNK,
                    source=Layer.L3_REASONING,
                    payload={"stream_id": "s", "index": 0, "text": "t"},
                )
            )
            await bus.wait_idle()

        stored = await db.fetch_events()
        assert [e.type for _, e in stored] == [EventType.USER_INPUT]
        rows = await db.fetchall("SELECT subscriber, error_type, error FROM dead_letters")
        assert [tuple(r) for r in rows] == [
            ("explode", "RuntimeError", "nope"),
            ("explode", "RuntimeError", "nope"),
        ]


async def test_persistence_failure_still_dispatches(tmp_path):
    async with Database(tmp_path / "bus.db") as db, EventBus(db=db) as bus:
        got: list[str] = []
        bus.subscribe(lambda e: got.append(e.id))
        ghost = AgentEvent(type=EventType.USER_INPUT, source=Layer.UI, session_id="missing")
        await bus.publish(ghost)
        await bus.wait_idle()
        assert got == [ghost.id]
        assert bus.dead_letters[0].subscriber == "persistence"
        assert bus.dead_letters[0].error_type == "IntegrityError"
