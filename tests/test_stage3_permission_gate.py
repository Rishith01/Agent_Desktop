import asyncio
from types import SimpleNamespace

import pytest

from backend.core.bus import EventBus
from backend.core.schemas import AgentEvent, EventType, ExecutionMode, RiskTier, ToolCall
from backend.core.state import AgentState
from backend.l5_execution.mcp_files import FilesTools, build_files_server
from backend.l5_execution.mcp_manager import MCPManager
from backend.l6_verification.permission_gate import Decision, PermissionGate, policy
from backend.l6_verification.undo_staging import UndoStaging

ASKS = {
    (ExecutionMode.MANUAL, RiskTier.STANDARD),
    (ExecutionMode.MANUAL, RiskTier.SENSITIVE),
    (ExecutionMode.AUTO, RiskTier.SENSITIVE),
}
MATRIX = [(m, t) for m in ExecutionMode for t in RiskTier]


@pytest.mark.parametrize(("mode", "tier"), MATRIX)
def test_policy_table(mode, tier):
    expected = Decision.ASK if (mode, tier) in ASKS else Decision.ALLOW
    assert policy(mode, tier) is expected


@pytest.fixture
async def rig(tmp_path):
    state = AgentState(workspace_root=tmp_path / "ws")
    state.ensure_workspace()
    async with EventBus() as bus:
        gate = PermissionGate(state, bus=bus, timeout_s=2)
        yield SimpleNamespace(state=state, bus=bus, gate=gate, ws=state.workspace_root)


def auto_answer(rig, approved: bool, by: str = "ui") -> list[AgentEvent]:
    asked: list[AgentEvent] = []

    def on_request(event: AgentEvent) -> None:
        asked.append(event)
        assert rig.gate.resolve(event.correlation_id, approved, by=by)

    rig.bus.subscribe(on_request, EventType.PERMISSION_REQUESTED)
    return asked


@pytest.mark.parametrize("answer", [True, False])
@pytest.mark.parametrize(("mode", "tier"), MATRIX)
async def test_gate_matrix(rig, mode, tier, answer):
    await rig.state.set_mode(mode)
    asked = auto_answer(rig, answer)
    outcome = await rig.gate.request(ToolCall(name="x", risk_tier=tier))
    if (mode, tier) in ASKS:
        assert len(asked) == 1
        assert asked[0].payload["call"]["risk_tier"] == int(tier)
        assert asked[0].payload["mode"] == mode.value
        assert (outcome.approved, outcome.decided_by) == (answer, "ui")
    else:
        assert asked == []
        assert (outcome.approved, outcome.decided_by) == (True, "policy")
    assert rig.gate.pending == []


TIER_TOOLS = {
    RiskTier.READ_ONLY: ("files_read", {"path": "seed.txt"}),
    RiskTier.STANDARD: ("files_write", {"path": "new.txt", "content": "hi"}),
    RiskTier.SENSITIVE: ("files_delete", {"path": "victim.txt"}),
}


@pytest.mark.parametrize("answer", [True, False])
@pytest.mark.parametrize(("mode", "tier"), MATRIX)
async def test_matrix_end_to_end_through_mcp(rig, mode, tier, answer):
    (rig.ws / "seed.txt").write_text("seed")
    (rig.ws / "victim.txt").write_text("victim")
    await rig.state.set_mode(mode)
    asked = auto_answer(rig, answer)
    manager = MCPManager(state=rig.state, gate=rig.gate, bus=rig.bus)
    manager.register("files", build_files_server(FilesTools(rig.ws, undo=UndoStaging(rig.ws))))
    async with manager:
        name, args = TIER_TOOLS[tier]
        result = await manager.call(name, args)

    should_run = (mode, tier) not in ASKS or answer
    assert result.ok is should_run, result.error
    assert len(asked) == (1 if (mode, tier) in ASKS else 0)
    if tier is RiskTier.STANDARD:
        assert (rig.ws / "new.txt").exists() is should_run
    if tier is RiskTier.SENSITIVE:
        assert (rig.ws / "victim.txt").exists() is not should_run
    if not should_run:
        assert result.error == "permission denied (ui)"


async def test_caller_cannot_downgrade_tier(rig):
    await rig.state.set_mode(ExecutionMode.AUTO)
    asked = auto_answer(rig, False)
    (rig.ws / "victim.txt").write_text("v")
    manager = MCPManager(state=rig.state, gate=rig.gate, bus=rig.bus)
    manager.register("files", build_files_server(FilesTools(rig.ws)))
    async with manager:
        sneaky = ToolCall(name="files_delete", arguments={"path": "victim.txt"}, risk_tier=0)
        result = await manager.call(sneaky)
    assert not result.ok
    assert asked[0].payload["call"]["risk_tier"] == 2
    assert (rig.ws / "victim.txt").exists()


async def test_timeout_denies(rig):
    await rig.state.set_mode(ExecutionMode.MANUAL)
    rig.gate.timeout_s = 0.05
    events: list[AgentEvent] = []
    rig.bus.subscribe(events.append, EventType.PERMISSION_TIMEOUT, EventType.PERMISSION_DENIED)
    outcome = await rig.gate.request(ToolCall(name="x", risk_tier=RiskTier.STANDARD))
    assert (outcome.approved, outcome.decided_by) == (False, "timeout")
    assert outcome.waited_ms >= 40
    await rig.bus.wait_idle()
    assert [e.type for e in events] == [EventType.PERMISSION_TIMEOUT, EventType.PERMISSION_DENIED]


async def test_halt_denies_pending_and_future_requests(rig):
    await rig.state.set_mode(ExecutionMode.MANUAL)
    rig.state.bind_loop()
    call = ToolCall(name="x", risk_tier=RiskTier.SENSITIVE)
    waiter = asyncio.create_task(rig.gate.request(call))
    while not rig.gate.pending:
        await asyncio.sleep(0)
    await asyncio.to_thread(rig.state.halt, "hotkey", triggered_by="test")
    outcome = await asyncio.wait_for(waiter, 1)
    assert (outcome.approved, outcome.decided_by) == (False, "halt")

    again = await rig.gate.request(ToolCall(name="x", risk_tier=RiskTier.READ_ONLY))
    assert (again.approved, again.decided_by) == (False, "halt")


async def test_resolve_rules(rig):
    await rig.state.set_mode(ExecutionMode.MANUAL)
    assert rig.gate.resolve("unknown", True) is False
    call = ToolCall(name="x", risk_tier=RiskTier.STANDARD)
    waiter = asyncio.create_task(rig.gate.request(call))
    while not rig.gate.pending:
        await asyncio.sleep(0)
    assert rig.gate.pending[0].call.id == call.id
    await asyncio.to_thread(rig.gate.resolve_threadsafe, call.id, True, by="telegram")
    outcome = await asyncio.wait_for(waiter, 1)
    assert (outcome.approved, outcome.decided_by) == (True, "telegram")
    assert rig.gate.resolve(call.id, False) is False


async def test_concurrent_requests_resolved_independently(rig):
    await rig.state.set_mode(ExecutionMode.MANUAL)
    calls = [ToolCall(name=f"t{i}", risk_tier=RiskTier.STANDARD) for i in range(5)]
    tasks = [asyncio.create_task(rig.gate.request(c)) for c in calls]
    while len(rig.gate.pending) < 5:
        await asyncio.sleep(0)
    for i, c in enumerate(calls):
        rig.gate.resolve(c.id, i % 2 == 0)
    outcomes = await asyncio.gather(*tasks)
    assert [o.approved for o in outcomes] == [True, False, True, False, True]
