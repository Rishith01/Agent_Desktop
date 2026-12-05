import asyncio
import logging
import random
import traceback
from pathlib import Path

import pytest

from backend.core.bus import EventBus
from backend.core.schemas import AgentEvent, EventType, ThoughtSteered
from backend.core.state import AgentState
from backend.l3_reasoning.gateway import (
    STEER_MARKER,
    AllRoutesFailedError,
    GatewayError,
    ModelGateway,
    ModelRoute,
    NonRetryableModelError,
    SteeringRejectedError,
    ThinkTagParser,
    load_routes,
)
from backend.l3_reasoning.key_vault import KeyVault
from backend.l3_reasoning.usage_tracker import BudgetExceededError, UsageTracker
from backend.l4_memory.db import Database
from tests.llm_fakes import (
    WAIT,
    APIConnectionError,
    FakeClock,
    FakeProvider,
    MemoryKeyring,
    RateLimitError,
    ServiceUnavailableError,
    StatusError,
    chunk,
    tool_delta,
)

KEYS = {
    "gemini": "AIzaSyFAKE-gemini-0123456789abcdefghij",
    "groq": "gsk_FAKEgroqKey0123456789abcdef",
    "openrouter": "sk-or-v1-FAKEopenrouter0123456789abcdef",
    "anthropic": "sk-ant-api03-FAKEanthropic0123456789",
}

A = ModelRoute(name="a", model="gemini/a", provider="gemini")
B = ModelRoute(name="b", model="groq/b", provider="groq")
C = ModelRoute(name="c", model="openrouter/c", provider="openrouter", supports_prefill=True)
D = ModelRoute(
    name="d",
    model="ollama_chat/d",
    provider="ollama",
    supports_prefill=True,
    think_tags=True,
)
P = ModelRoute(
    name="p",
    model="anthropic/p",
    provider="anthropic",
    tier="byok",
    input_cost_per_mtok=5.0,
    output_cost_per_mtok=5.0,
)

USER = [{"role": "user", "content": "do the thing"}]


def make_gateway(provider, routes=(A, B, C), *, keys=KEYS, **kwargs) -> ModelGateway:
    vault = KeyVault(backend=MemoryKeyring(keys), env={})
    return ModelGateway({"planner": list(routes)}, vault=vault, completion_fn=provider, **kwargs)


def ok(text="hello", usage=(10, 2)):
    return [chunk(content=text), chunk(usage=usage)]


@pytest.fixture
async def bus():
    async with EventBus() as event_bus:
        yield event_bus


async def collect(bus: EventBus, *types: EventType) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    bus.subscribe(events.append, *types)
    return events


async def test_failover_chaos_429_503_connection_then_success(bus):
    provider = (
        FakeProvider()
        .script("gemini/a", RateLimitError("slow down"), ok("from a"))
        .script("groq/b", ServiceUnavailableError(), ok("from b"))
        .script("openrouter/c", APIConnectionError("reset"), ok("from c"))
    )
    clock = FakeClock()
    errors = await collect(bus, EventType.ERROR)
    gw = make_gateway(provider, bus=bus, clock=clock)

    with pytest.raises(AllRoutesFailedError) as info:
        await gw.complete("planner", USER)
    assert [f.status for f in info.value.failures] == [429, 503, None]

    result = await gw.complete("planner", USER)
    assert result.route == "b"
    assert result.text == "from b"
    assert provider.models_called == ["gemini/a", "groq/b", "openrouter/c", "groq/b"]
    assert gw.cooldown_remaining("a") == pytest.approx(30.0)

    clock.now += 31
    result = await gw.complete("planner", USER)
    assert result.route == "a"
    await bus.wait_idle()
    assert len(errors) == 3
    assert all(e.payload["recoverable"] for e in errors)


async def test_randomized_failover_chaos():
    rng = random.Random(1234)
    failures = [
        lambda: RateLimitError(),
        lambda: ServiceUnavailableError(),
        lambda: StatusError(500),
        lambda: StatusError(502),
        lambda: StatusError(504),
        lambda: APIConnectionError("dropped"),
        lambda: TimeoutError("timed out"),
    ]
    attempts_per_call: list[list[tuple[str, bool]]] = []
    current: list[tuple[str, bool]] = []

    def flaky(kwargs):
        if rng.random() < 0.6:
            current.append((kwargs["model"], False))
            return failures[rng.randrange(len(failures))]()
        current.append((kwargs["model"], True))
        return ok(kwargs["model"])

    provider = FakeProvider()
    for route in (A, B, C):
        provider.script(route.model, flaky)
    gw = make_gateway(provider, rate_limit_cooldown_s=0)

    successes = 0
    for _ in range(200):
        current.clear()
        try:
            result = await gw.complete("planner", USER)
        except AllRoutesFailedError as exc:
            assert len(exc.failures) == len(current) == 3
            assert not any(ok_ for _, ok_ in current)
        else:
            successes += 1
            assert current[-1] == (result.model, True)
            assert not any(ok_ for _, ok_ in current[:-1])
            assert result.text == result.model
        attempts_per_call.append(list(current))
    assert successes > 150


async def test_mid_stream_failure_continues_on_next_route():
    provider = (
        FakeProvider()
        .script(
            "gemini/a",
            [chunk(reasoning="step one, "), chunk(reasoning="halfway"), ServiceUnavailableError()],
        )
        .script("groq/b", [chunk(reasoning=" step two"), chunk(content="answer")])
    )
    gw = make_gateway(provider)
    stream = gw.stream("planner", USER)
    kinds = [d.kind async for d in stream]
    result = await stream.result()

    assert result.thought == "step one, halfway step two"
    assert result.text == "answer"
    assert result.route == "b"
    assert "failover" in kinds
    continuation = provider.calls[1]["messages"][-1]
    assert continuation["role"] == "user"
    assert "step one, halfway" in continuation["content"]
    assert len(result.usage) == 2


async def test_bad_request_is_not_retried():
    provider = FakeProvider().script("gemini/a", StatusError(400, "invalid schema"))
    gw = make_gateway(provider)
    with pytest.raises(NonRetryableModelError, match="invalid schema"):
        await gw.complete("planner", USER)
    assert provider.models_called == ["gemini/a"]


async def test_auth_failure_marks_route_broken():
    provider = (
        FakeProvider()
        .script("gemini/a", StatusError(401, "bad key"))
        .script("groq/b", ok("from b"))
    )
    gw = make_gateway(provider)
    assert (await gw.complete("planner", USER)).route == "b"
    assert gw.cooldown_remaining("a") > 500
    assert gw.candidates("planner")[-1].name == "a"


async def test_daily_budget_cap_of_one_cent(tmp_path, bus):
    async with Database(tmp_path / "u.db") as db:
        tracker = UsageTracker(db, daily_budget_usd=0.01, bus=bus)
        budget_events = await collect(bus, EventType.BUDGET_EXCEEDED)
        provider = (
            FakeProvider()
            .script("anthropic/p", ok("paid answer", usage=(1000, 1000)))
            .script("gemini/a", ok("free answer"))
        )
        gw = make_gateway(provider, routes=(A, P), tracker=tracker, bus=bus)
        gw.set_pro(True)

        first = await gw.complete("planner", USER)
        assert first.route == "p"
        assert first.total_cost_usd == pytest.approx(0.01)
        assert await tracker.spent_today() == pytest.approx(0.01)
        with pytest.raises(BudgetExceededError):
            await tracker.ensure_within_budget()

        second = await gw.complete("planner", USER)
        assert second.route == "a"
        assert second.total_cost_usd == 0
        assert provider.models_called == ["anthropic/p", "gemini/a"]

        paid_only = make_gateway(provider, routes=(P,), tracker=tracker)
        paid_only.set_pro(True)
        with pytest.raises(BudgetExceededError):
            await paid_only.complete("planner", USER)
        assert provider.models_called == ["anthropic/p", "gemini/a"]

        await bus.wait_idle()
        assert len(budget_events) == 1
        assert budget_events[0].payload["budget_usd"] == 0.01


async def test_no_api_key_leaks_into_logs_errors_or_events(caplog, bus):
    gemini, groq, openrouter = KEYS["gemini"], KEYS["groq"], KEYS["openrouter"]
    provider = (
        FakeProvider()
        .script(
            "gemini/a",
            ServiceUnavailableError(
                f"POST https://generativelanguage.googleapis.com/v1/models/a?key={gemini} failed"
            ),
        )
        .script("groq/b", StatusError(401, f"Invalid header Authorization: Bearer {groq}"))
        .script("openrouter/c", StatusError(400, f"bad request for api_key={openrouter} model c"))
    )
    events = await collect(bus)
    gw = make_gateway(provider, bus=bus)
    caplog.set_level(logging.DEBUG)

    with pytest.raises(NonRetryableModelError) as info:
        await gw.complete("planner", USER)
    await bus.wait_idle()

    exc = info.value
    rendered = "".join(traceback.format_exception(exc))
    surfaces = {
        "message": str(exc),
        "traceback": rendered,
        "logs": caplog.text,
        "events": "\n".join(e.model_dump_json() for e in events),
    }
    for surface, text in surfaces.items():
        for secret in (gemini, groq, openrouter, KEYS["anthropic"]):
            assert secret not in text, f"key leaked via {surface}"
    assert exc.__cause__ is None and exc.__context__ is None
    assert "***" in surfaces["events"]
    assert provider.calls[0]["api_key"] == gemini

    provider2 = FakeProvider().script("gemini/a", RateLimitError(f"quota for key {gemini}"))
    gw2 = make_gateway(provider2, routes=(A,))
    with pytest.raises(AllRoutesFailedError) as info2:
        await gw2.complete("planner", USER)
    assert gemini not in "".join(traceback.format_exception(info2.value))
    assert gemini not in repr(info2.value.failures)


async def test_synthetic_continuation_steering(bus):
    provider = FakeProvider().script(
        "gemini/a",
        [
            chunk(reasoning="I will open the browser. "),
            chunk(reasoning="Then search the web for it."),
            WAIT,
        ],
        [chunk(reasoning="Opening the file explorer."), chunk(content="Done.")],
    )
    steered_events = await collect(bus, EventType.THOUGHT_STEERED)
    chunk_events = await collect(bus, EventType.THOUGHT_CHUNK)
    gw = make_gateway(provider, routes=(A,), bus=bus)
    stream = gw.stream("planner", USER)

    deltas = []
    async for delta in stream:
        deltas.append(delta)
        if stream.thought.endswith("web for it."):
            break
    first_stream = provider.streams[0]
    cut = len("I will open the browser. ")
    steered = await stream.steer(cut, "  Use the file explorer instead  ")

    assert first_stream.closed
    async for delta in stream:
        deltas.append(delta)
    result = await stream.result()

    marker = STEER_MARKER.format(note="Use the file explorer instead")
    assert result.thought == "I will open the browser. " + marker + "Opening the file explorer."
    assert result.text == "Done."
    assert result.steer_count == 1
    assert steered == ThoughtSteered(
        stream_id=stream.id,
        cut_offset=cut,
        kept_prefix="I will open the browser. ",
        steering_text="Use the file explorer instead",
        strategy="synthetic_continuation",
    )
    anchor = provider.calls[1]["messages"][-1]
    assert anchor["role"] == "user"
    assert (
        "<partial_reasoning>\nI will open the browser. \n</partial_reasoning>" in anchor["content"]
    )
    assert "Use the file explorer instead" in anchor["content"]
    assert provider.calls[1]["messages"][:-1] == USER
    assert [d.kind for d in deltas].count("steered") == 1
    assert next(d for d in deltas if d.kind == "steered").cut_offset == cut

    await bus.wait_idle()
    assert [e.payload["cut_offset"] for e in steered_events] == [cut]
    indexes = [e.payload["index"] for e in chunk_events]
    assert indexes == list(range(len(indexes)))


async def test_native_prefill_steering_with_think_tags():
    provider = FakeProvider().script(
        "ollama_chat/d",
        [chunk(content="<thi"), chunk(content="nk>Plan: delete "), chunk(content="temp"), WAIT],
        [chunk(content="list them first</th"), chunk(content="ink>Listed 3 files.")],
    )
    gw = make_gateway(provider, routes=(D,))
    stream = gw.stream("planner", USER)
    async for _ in stream:
        if stream.thought == "Plan: delete temp":
            break
    await stream.steer(len("Plan: "), "only list them")
    result = await stream.result()

    marker = STEER_MARKER.format(note="only list them")
    prefill = provider.calls[1]["messages"][-1]
    assert prefill == {"role": "assistant", "content": "<think>Plan: " + marker}
    assert result.thought == "Plan: " + marker + "list them first"
    assert result.text == "Listed 3 files."
    assert "api_key" not in provider.calls[0]


async def test_steering_validation_and_guard():
    provider = FakeProvider().script("gemini/a", [chunk(reasoning="abc"), WAIT])
    allow = {"value": False}

    async def guard(stream, offset):
        return allow["value"]

    gw = make_gateway(provider, routes=(A,))
    stream = gw.stream("planner", USER, steer_guard=guard)
    async for _ in stream:
        break
    with pytest.raises(ValueError):
        await stream.steer(99, "x")
    with pytest.raises(ValueError):
        await stream.steer(1, "   ")
    with pytest.raises(SteeringRejectedError):
        await stream.steer(1, "nope")
    assert not provider.streams[0].closed
    await stream.aclose()
    assert provider.streams[0].closed
    with pytest.raises(GatewayError, match="closed"):
        await stream.result()


async def test_steer_after_completion_restarts_from_cut():
    provider = FakeProvider().script(
        "gemini/a",
        [chunk(reasoning="alpha beta"), chunk(content="first answer")],
        [chunk(reasoning=" gamma"), chunk(content="second answer")],
    )
    gw = make_gateway(provider, routes=(A,))
    stream = gw.stream("planner", USER)
    first = await stream.result()
    assert first.text == "first answer"
    await stream.steer(len("alpha"), "reconsider")
    kinds = [d.kind async for d in stream]
    second = await stream.result()
    assert kinds[kinds.index("steered") + 1 :] == ["thought", "text"]
    assert second.thought == "alpha" + STEER_MARKER.format(note="reconsider") + " gamma"
    assert second.text == "second answer"


async def test_emergency_halt_cancels_stream(tmp_path):
    provider = FakeProvider().script("gemini/a", [chunk(reasoning="working"), WAIT])
    state = AgentState(workspace_root=tmp_path)
    gw = make_gateway(provider, routes=(A,), state=state)
    stream = gw.stream("planner", USER)
    async for _ in stream:
        break
    waiter = asyncio.create_task(stream.result())
    await asyncio.sleep(0)
    state.halt("hotkey", triggered_by="test")
    with pytest.raises(GatewayError, match="cancelled"):
        await asyncio.wait_for(waiter, 0.5)
    assert provider.streams[0].closed
    assert len(stream.usage) == 1


async def test_cancelling_result_closes_stream():
    provider = FakeProvider().script("gemini/a", [chunk(reasoning="x"), WAIT])
    gw = make_gateway(provider, routes=(A,))
    stream = gw.stream("planner", USER)
    async for _ in stream:
        break
    task = asyncio.create_task(stream.result())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.streams[0].closed


async def test_usage_ttft_and_tool_calls():
    provider = FakeProvider(delay=0.01).script(
        "gemini/a",
        [
            chunk(tool_calls=[tool_delta(0, id="call_1", name="files.read", args='{"pa')]),
            chunk(tool_calls=[tool_delta(0, args='th": "a.txt"}')]),
            chunk(tool_calls=[tool_delta(1, id="call_2", name="files.list", args="{}")]),
            chunk(usage=(42, 7)),
        ],
    )
    gw = make_gateway(provider, routes=(A,))
    result = await gw.complete("planner", USER, tools=[{"type": "function"}])
    assert result.tool_calls == [
        {"id": "call_1", "name": "files.read", "arguments": '{"path": "a.txt"}'},
        {"id": "call_2", "name": "files.list", "arguments": "{}"},
    ]
    usage = result.usage[0]
    assert (usage.prompt_tokens, usage.completion_tokens) == (42, 7)
    assert usage.ttft_ms is not None and usage.ttft_ms >= 5
    assert usage.cost_usd == 0 and not usage.is_byok
    call = provider.calls[0]
    assert call["tools"] == [{"type": "function"}]
    assert call["stream"] is True and call["stream_options"] == {"include_usage": True}


def test_candidate_ordering_pins_pro_and_missing_keys():
    gw = make_gateway(FakeProvider(), routes=(A, B, C, D, P))
    assert [r.name for r in gw.candidates("planner")] == ["a", "b", "c", "d"]
    gw.set_pro(True)
    assert [r.name for r in gw.candidates("planner")] == ["p", "a", "b", "c", "d"]
    gw.pin("planner", "c")
    assert [r.name for r in gw.candidates("planner")][:2] == ["c", "p"]
    gw.set_pro(False)
    gw.pin("planner", "p")
    assert gw.candidates("planner")[0].name == "p"
    gw.pin("planner", None)
    with pytest.raises(GatewayError):
        gw.pin("planner", "zzz")
    with pytest.raises(GatewayError):
        gw.candidates("nope")

    keyless = make_gateway(FakeProvider(), routes=(A, B, D), keys={"groq": KEYS["groq"]})
    assert [r.name for r in keyless.candidates("planner")] == ["b", "d"]
    nothing = make_gateway(FakeProvider(), routes=(A,), keys={})
    with pytest.raises(GatewayError, match="missing API keys"):
        nothing.candidates("planner")
    with pytest.raises(GatewayError, match="duplicate"):
        make_gateway(FakeProvider(), routes=(A, A))


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["<think>abc</think>xyz"], [("thought", "abc"), ("text", "xyz")]),
        (
            ["<", "th", "ink>a", "b</", "think", ">c"],
            [("thought", "a"), ("thought", "b"), ("text", "c")],
        ),
        (["plain <b>text</b>"], [("text", "plain <b>text</b>")]),
        (["a <thin", "g"], [("text", "a "), ("text", "<thing")]),
    ],
)
def test_think_tag_parser_handles_split_tags(chunks, expected):
    parser = ThinkTagParser()
    out = []
    for piece in chunks:
        out.extend(parser.feed(piece))
    out.extend(parser.flush())
    assert out == expected


def test_shipped_model_config_parses(tmp_path):
    routes = load_routes(Path("config/models.toml"))
    assert {"planner", "router", "vision", "compactor"} <= set(routes)
    assert all(r.tier in {"free", "byok"} for rs in routes.values() for r in rs)
    bad = tmp_path / "bad.toml"
    bad.write_text('[[roles.planner]]\nname="x"\nmodel="m"\nprovider="p"\nbogus=1\n')
    with pytest.raises(GatewayError, match="invalid route"):
        load_routes(bad)


async def test_warmup_is_noop_for_injected_provider():
    gw = make_gateway(FakeProvider())
    await gw.warmup()
