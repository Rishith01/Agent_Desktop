import asyncio
import sys
from types import SimpleNamespace

import pytest

from backend.core.bus import EventBus
from backend.core.schemas import AgentEvent, EventType, ExecutionMode
from backend.core.state import AgentState
from backend.l2_perception.geometry import Rect, ScreenGeometry
from backend.l2_perception.grounding import HybridLocator
from backend.l2_perception.screen_capture import ScreenCapture
from backend.l2_perception.uia_tree import UIATree
from backend.l2_perception.vision_grounder import VisionGrounder
from backend.l5_execution.mcp_desktop import DesktopTools, build_desktop_server, normalize_keys
from backend.l5_execution.mcp_manager import MCPManager
from backend.l6_verification.loop_detector import LoopDetector
from backend.l6_verification.permission_gate import PermissionGate
from backend.l6_verification.state_verifier import StateVerifier
from tests.desktop_fakes import FakeGateway, FakeInput, FakeScreen, FakeUIA, element

G = ScreenGeometry(1920, 1080, scale=1.0)
FAST = {"settle_s": 0.0, "timeout_s": 0.3, "poll_s": 0.05}


def verifier(screen=None, uia=None, bus=None, **kw):
    capture = ScreenCapture(screen) if screen is not None else None
    tree = UIATree(uia) if uia is not None else None
    return StateVerifier(capture=capture, uia=tree, bus=bus, **{**FAST, **kw})


async def test_visible_change_is_verified():
    screen = FakeScreen(G)
    v = verifier(screen)

    async def act():
        screen.paint(Rect(0, 0, 960, 540), (250, 250, 250))
        return "done"

    result, verdict = await v.verify(act)
    assert result == "done"
    assert verdict.changed is True
    assert "screen_dhash" in verdict.reasons or "screen_pixels" in verdict.reasons


async def test_silent_failure_reports_no_state_change():
    async with EventBus() as bus:
        events: list[AgentEvent] = []
        bus.subscribe(events.append, EventType.NO_STATE_CHANGE, EventType.STATE_VERIFIED)
        v = verifier(FakeScreen(G), FakeUIA([element("OK", Rect(0, 0, 10, 10))]), bus)

        async def noop():
            return None

        _, verdict = await v.verify(noop, description="desktop_click", correlation_id="call-1")
        await bus.wait_idle()
    assert verdict.changed is False
    assert verdict.elapsed_ms >= 300
    assert [e.type for e in events] == [EventType.NO_STATE_CHANGE]
    assert events[0].correlation_id == "call-1"
    assert events[0].payload["action"] == "desktop_click"


async def test_small_change_detected_only_through_target_region():
    screen = FakeScreen(G)
    field = Rect(800, 500, 1000, 520)
    v = verifier(screen)

    async def type_one_char():
        screen.paint(Rect(810, 505, 816, 515), (255, 255, 255))

    _, without_region = await v.verify(type_one_char)
    assert without_region.changed is False

    async def type_another():
        screen.paint(Rect(820, 505, 826, 515), (255, 255, 255))

    _, with_region = await v.verify(type_another, region=field)
    assert with_region.changed is True
    assert with_region.reasons == ("target_region",)


@pytest.mark.parametrize("scale", [1.0, 1.5])
async def test_blinking_caret_is_not_a_change(scale):
    geometry = ScreenGeometry(1920, 1080, scale=scale)
    screen = FakeScreen(geometry)
    v = verifier(screen)
    caret_h = round(16 * scale)

    async def blink():
        screen.paint(Rect(850, 502, 852, 502 + caret_h), (255, 255, 255))

    _, verdict = await v.verify(blink, region=Rect(800, 500, 1000, 520))
    assert verdict.changed is False


async def test_ui_tree_change_detected_without_pixels():
    uia = FakeUIA([element("Name", Rect(0, 0, 100, 20), "EditControl", value="")])
    v = verifier(FakeScreen(G), uia)

    async def set_value():
        uia.elements = [element("Name", Rect(0, 0, 100, 20), "EditControl", value="Ada")]

    _, verdict = await v.verify(set_value)
    assert verdict.changed is True and verdict.reasons == ("ui_tree",)


async def test_slow_change_within_timeout_is_caught():
    screen = FakeScreen(G)
    v = verifier(screen, timeout_s=1.0)

    async def act():
        asyncio.get_running_loop().call_later(
            0.3, screen.paint, Rect(0, 0, 1920, 1080), (200, 10, 10)
        )

    _, verdict = await v.verify(act)
    assert verdict.changed is True
    assert 250 <= verdict.elapsed_ms < 1000


async def test_unverifiable_without_sensors():
    v = StateVerifier(**FAST)

    async def act():
        return 1

    _, verdict = await v.verify(act)
    assert verdict.changed is None


async def test_three_strike_loop_breaker():
    async with EventBus() as bus:
        loops: list[AgentEvent] = []
        bus.subscribe(loops.append, EventType.LOOP_DETECTED)
        d = LoopDetector(bus=bus)
        args = {"target": "Submit"}
        assert not (await d.record("desktop_click", args, changed=False)).looping
        assert not (await d.record("desktop_click", args, changed=False)).looping
        third = await d.record("desktop_click", {"target": " submit "}, changed=False)
        assert third.looping and third.repeats == 3
        assert "failed 3 times" in third.reason
        assert d.is_blocked("desktop_click", args)
        assert not d.is_blocked("desktop_click", {"target": "Cancel"})
        await bus.wait_idle()
    assert len(loops) == 1


async def test_progressing_repeats_are_allowed_until_hard_limit():
    d = LoopDetector(hard_limit=6)
    for _ in range(5):
        assert not (await d.record("desktop_hotkey", {"keys": "down"}, changed=True)).looping
    assert (await d.record("desktop_hotkey", {"keys": "down"}, changed=True)).looping


async def test_strikes_must_be_consecutive_and_silent():
    d = LoopDetector()
    args = {"x": 500, "y": 500}
    await d.record("desktop_click", args, changed=False)
    await d.record("desktop_click", args, changed=True)
    await d.record("desktop_click", args, changed=False)
    assert not (await d.record("desktop_click", args, changed=False)).looping
    assert (await d.record("desktop_click", args, changed=False)).looping


async def test_cycle_detection_and_unblocking():
    d = LoopDetector()
    a, b = {"target": "Next"}, {"target": "Back"}
    verdicts = []
    for _ in range(3):
        verdicts.append(await d.record("desktop_click", a, changed=True))
        verdicts.append(await d.record("desktop_click", b, changed=True))
    assert verdicts[-1].looping and "cycle of 2" in verdicts[-1].reason
    assert d.is_blocked("desktop_click", a) and d.is_blocked("desktop_click", b)
    await d.record("desktop_type", {"text": "hello"}, changed=True)
    assert not d.is_blocked("desktop_click", a)
    for _ in range(3):
        await d.record("desktop_click", a, changed=False)
    d.reset()
    assert not d.is_blocked("desktop_click", a)


async def test_coordinate_quantization():
    d = LoopDetector()
    assert d.signature("c", {"x": 501, "y": 299}) == d.signature("c", {"x": 498, "y": 302})
    assert d.signature("c", {"x": 501}) != d.signature("c", {"x": 530})


@pytest.fixture
async def rig(tmp_path):
    screen = FakeScreen(G)
    submit = Rect(900, 600, 1020, 640)
    uia = FakeUIA(
        [element("Submit", submit), element("Name", Rect(800, 500, 1100, 520), "EditControl")]
    )
    capture = ScreenCapture(screen)
    tree = UIATree(uia)
    inp = FakeInput()
    state = AgentState(workspace_root=tmp_path, mode=ExecutionMode.AUTO)
    async with EventBus() as bus:
        tools = DesktopTools(
            locator=HybridLocator(
                capture=capture,
                uia=tree,
                grounder=VisionGrounder(FakeGateway(['{"found": false}'])),
            ),
            input_backend=inp,
            verifier=StateVerifier(capture=capture, uia=tree, bus=bus, **FAST),
            loop=LoopDetector(bus=bus),
            state=state,
        )
        gate = PermissionGate(state, bus=bus, timeout_s=1)
        manager = MCPManager(state=state, gate=gate, bus=bus)
        manager.register("desktop", build_desktop_server(tools))
        async with manager:
            yield SimpleNamespace(
                manager=manager,
                screen=screen,
                inp=inp,
                uia=uia,
                bus=bus,
                gate=gate,
                state=state,
                submit=submit,
                tools=tools,
            )


async def test_desktop_click_verified_through_mcp(rig):
    rig.inp.on_click = lambda x, y: rig.screen.paint(Rect(0, 0, 1920, 300), (0, 120, 255))
    result = await rig.manager.call("desktop_click", {"target": "Submit"})
    assert result.ok, result.error
    out = result.output
    assert out["state_changed"] is True and out["loop_detected"] is False
    assert out["target"]["source"] == "uia" and out["target"]["name"] == "Submit"
    assert rig.inp.events == [("click", *rig.submit.center, "left", 1)]


async def test_silent_clicks_trip_loop_breaker_through_mcp(rig):
    events: list[AgentEvent] = []
    rig.bus.subscribe(events.append, EventType.NO_STATE_CHANGE, EventType.LOOP_DETECTED)
    outputs = []
    for _ in range(3):
        result = await rig.manager.call("desktop_click", {"target": "Submit"})
        assert result.ok
        outputs.append(result.output)
    assert all(o["state_changed"] is False for o in outputs)
    assert "silently failed" in outputs[0]["warning"]
    assert [o["loop_detected"] for o in outputs] == [False, False, True]

    fourth = await rig.manager.call("desktop_click", {"target": "Submit"})
    assert not fourth.ok and "failed repeatedly" in fourth.error
    assert len(rig.inp.events) == 3

    other = await rig.manager.call("desktop_click", {"x": 100, "y": 100})
    assert other.ok
    await rig.bus.wait_idle()
    kinds = [e.type for e in events]
    assert kinds.count(EventType.NO_STATE_CHANGE) == 4
    assert kinds.count(EventType.LOOP_DETECTED) == 1


async def test_type_hotkey_scroll_and_validation(rig):
    rig.inp.on_type = lambda text: rig.screen.paint(Rect(805, 503, 900, 517), (255, 255, 255))
    typed = await rig.manager.call(
        "desktop_type", {"text": "Ada", "target": "Name", "press_enter": True}
    )
    assert typed.ok and typed.output["state_changed"] is True
    assert [e[0] for e in rig.inp.events] == ["click", "type", "hotkey"]

    unicode = await rig.manager.call("desktop_type", {"text": "नमस्ते"})
    assert not unicode.ok and "non-ASCII" in unicode.error

    for keys in (["ctrl", "alt", "delete"], ["Control", "Alt", "Escape"], ["win", "L"]):
        blocked = await rig.manager.call("desktop_hotkey", {"keys": keys})
        assert not blocked.ok and "blocked hotkey" in blocked.error
    ok = await rig.manager.call("desktop_hotkey", {"keys": ["Control", "S"]})
    assert ok.ok and rig.inp.events[-1] == ("hotkey", ("ctrl", "s"))

    scrolled = await rig.manager.call("desktop_scroll", {"amount": -3})
    assert scrolled.ok and rig.inp.events[-1] == ("scroll", -3, *G.from_norm(500, 500))

    for bad in ({"x": 1001, "y": 5}, {"x": 5}, {}):
        assert not (await rig.manager.call("desktop_click", bad)).ok
    assert normalize_keys(["Return"]) == ["enter"]


async def test_read_only_tools(rig):
    shot = await rig.manager.call("desktop_screenshot", {"max_side": 800})
    assert shot.ok and shot.output["screen"]["width"] == 1920
    tree = await rig.manager.call("desktop_ui_tree", {})
    assert tree.ok and {e["name"] for e in tree.output["elements"]} == {"Submit", "Name"}
    box = next(e["box"] for e in tree.output["elements"] if e["name"] == "Submit")
    assert box == list(G.rect_to_norm(rig.submit))
    found = await rig.manager.call("desktop_find", {"target": "submit"})
    assert found.ok and found.output["source"] == "uia"
    missing = await rig.manager.call("desktop_find", {"target": "Nonexistent"})
    assert not missing.ok


async def test_manual_mode_asks_before_clicking(rig):
    await rig.state.set_mode(ExecutionMode.MANUAL)

    def deny(event):
        rig.gate.resolve(event.correlation_id, False)

    rig.bus.subscribe(deny, EventType.PERMISSION_REQUESTED)
    result = await rig.manager.call("desktop_click", {"target": "Submit"})
    assert result.error == "permission denied (user)"
    assert rig.inp.events == []
    tiers = {t.name: int(t.risk_tier) for t in await rig.manager.tools()}
    assert tiers["desktop_screenshot"] == 0 and tiers["desktop_click"] == 1


async def test_halt_blocks_desktop_actions(rig):
    rig.state.halt("hotkey", triggered_by="test")
    result = await rig.manager.call("desktop_click", {"target": "Submit"})
    assert not result.ok
    assert rig.inp.events == []


@pytest.mark.skipif(sys.platform != "win32", reason="real Windows desktop")
async def test_windows_capture_and_uia_smoke():
    from backend.l2_perception.geometry import ensure_dpi_awareness
    from backend.l2_perception.screen_capture import MssBackend
    from backend.l2_perception.uia_tree import WindowsUIABackend

    ensure_dpi_awareness()
    capture = ScreenCapture(MssBackend())
    frame = await capture.agrab()
    assert frame.image.size == (frame.geometry.width, frame.geometry.height)
    assert frame.geometry.scale >= 1.0
    backend = WindowsUIABackend()
    try:
        snapshot = await UIATree(backend).snapshot(max_depth=6, max_elements=200)
    finally:
        backend.close()
    assert snapshot is not None
    assert snapshot.elements
