import asyncio
import subprocess
import sys
import threading
import time
from collections.abc import Callable

import pytest

from backend.core.bus import EventBus
from backend.core.kill_switch import (
    KillSwitch,
    NullHotkeyBackend,
    Win32HotkeyBackend,
    default_backend,
)
from backend.core.sandbox import SandboxViolation
from backend.core.schemas import AgentEvent, EmergencyHalt, EventType, ExecutionMode, ModeChanged
from backend.core.state import AgentState, HaltedError

HALT_BUDGET_S = 0.050


class FakeHotkeyBackend:
    def __init__(self) -> None:
        self.callback: Callable[[], None] | None = None
        self.stopped = False

    def start(self, callback: Callable[[], None]) -> None:
        self.callback = callback

    def stop(self) -> None:
        self.stopped = True

    def press_from_thread(self) -> float:
        started: list[float] = []

        def run() -> None:
            started.append(time.perf_counter())
            assert self.callback is not None
            self.callback()

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        return started[0]


@pytest.fixture
def state(tmp_path):
    return AgentState(workspace_root=tmp_path / "ws")


async def test_mode_change_publishes_event(tmp_path):
    async with EventBus() as bus:
        got: list[AgentEvent] = []
        bus.subscribe(got.append, EventType.MODE_CHANGED)
        st = AgentState(workspace_root=tmp_path, bus=bus, session_id=None)
        assert st.mode is ExecutionMode.AUTO
        assert await st.set_mode(ExecutionMode.MANUAL) is True
        assert await st.set_mode(ExecutionMode.MANUAL) is False
        await bus.wait_idle()
        assert len(got) == 1
        assert got[0].typed_payload() == ModeChanged(
            previous=ExecutionMode.AUTO, current=ExecutionMode.MANUAL
        )
        with pytest.raises(ValueError):
            await st.set_mode("reckless")


def test_workspace_resolution(state, tmp_path):
    root = state.ensure_workspace()
    assert root.is_dir()
    assert state.resolve("notes/a.txt") == root / "notes" / "a.txt"
    for bad in ["../outside.txt", "notes/../../x", str(tmp_path / "elsewhere"), "", "a\x00b"]:
        with pytest.raises(SandboxViolation):
            state.resolve(bad)


async def test_halt_cancels_all_tracked_work_within_50ms(state):
    async def sleeper() -> None:
        await asyncio.sleep(60)

    async def busy_worker() -> None:
        while True:
            sum(range(2000))
            await asyncio.sleep(0)

    thread_stopped = threading.Event()

    def blocking_worker() -> None:
        while not state.halt_event.wait(0.001):
            pass
        thread_stopped.set()

    backend = FakeHotkeyBackend()
    switch = KillSwitch(state, backend=backend)
    await switch.start()

    tasks = [state.track(sleeper(), name=f"sleep{i}") for i in range(25)]
    tasks.append(state.track(busy_worker(), name="busy"))
    tasks.append(state.track(asyncio.to_thread(blocking_worker), name="thread"))
    await asyncio.sleep(0.05)
    assert all(not t.done() for t in tasks)

    pressed_at = await asyncio.to_thread(backend.press_from_thread)
    await asyncio.wait(tasks, timeout=1)
    elapsed = time.perf_counter() - pressed_at

    assert all(t.cancelled() for t in tasks)
    assert thread_stopped.wait(0.05)
    assert elapsed < HALT_BUDGET_S, f"halt took {elapsed * 1000:.1f} ms"
    assert state.active_tasks == frozenset()
    assert state.halt_info is not None and state.halt_info.reason == "hotkey"
    await switch.stop()
    assert backend.stopped


async def test_halt_called_on_loop_thread(state):
    task = state.track(asyncio.sleep(60))
    await asyncio.sleep(0)
    start = time.perf_counter()
    assert state.halt("api", triggered_by="test") is True
    await asyncio.wait([task], timeout=1)
    assert task.cancelled()
    assert time.perf_counter() - start < HALT_BUDGET_S


async def test_halted_state_rejects_new_work_until_reset(state):
    state.halt("stop", triggered_by="test")
    assert state.halt("again") is False
    coro = asyncio.sleep(0)
    with pytest.raises(HaltedError, match="stop"):
        state.track(coro)
    with pytest.raises(HaltedError):
        state.check_halt()
    state.reset_halt()
    assert not state.halted
    await state.track(asyncio.sleep(0))


def test_halt_runs_cleanups_and_kills_subprocess(state):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        remove = state.add_cleanup(proc.kill)
        calls: list[str] = []
        state.add_cleanup(lambda: calls.append("ok"))
        state.add_cleanup(lambda: (_ for _ in ()).throw(RuntimeError("bad cleanup")))
        unregistered = state.add_cleanup(lambda: calls.append("removed"))
        unregistered()

        state.halt("stop", triggered_by="test")
        assert proc.wait(timeout=5) is not None
        assert calls == ["ok"]
        remove()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


async def test_kill_switch_publishes_single_emergency_halt(tmp_path):
    async with EventBus() as bus:
        halts: list[AgentEvent] = []
        bus.subscribe(halts.append, EventType.EMERGENCY_HALT)
        st = AgentState(workspace_root=tmp_path, session_id=None, bus=bus)
        backend = FakeHotkeyBackend()
        switch = KillSwitch(st, bus=bus, backend=backend)
        await switch.start()

        await asyncio.to_thread(backend.press_from_thread)
        await asyncio.to_thread(backend.press_from_thread)
        assert switch.trigger("remote /stop", triggered_by="telegram") is False
        await asyncio.sleep(0.01)
        await bus.wait_idle()

        assert len(halts) == 1
        assert halts[0].typed_payload() == EmergencyHalt(
            reason="hotkey", triggered_by="kill_switch"
        )
        assert halts[0].timestamp == st.halt_info.at

        st.reset_halt()
        assert switch.trigger("remote /stop", triggered_by="telegram") is True
        await asyncio.sleep(0.01)
        await bus.wait_idle()
        assert [h.payload["triggered_by"] for h in halts] == ["kill_switch", "telegram"]
        await switch.stop()


def test_default_backend_matches_platform():
    backend = default_backend()
    if sys.platform == "win32":
        assert isinstance(backend, Win32HotkeyBackend)
    else:
        assert isinstance(backend, NullHotkeyBackend)
        with pytest.raises(OSError):
            Win32HotkeyBackend()


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 global hotkey")
def test_win32_hotkey_fires_on_ctrl_alt_esc():
    import ctypes

    fired = threading.Event()
    backend = Win32HotkeyBackend()
    backend.start(fired.set)
    try:
        user32 = ctypes.WinDLL("user32")
        vk_control, vk_menu, vk_escape, keyup = 0x11, 0x12, 0x1B, 0x0002
        for vk in (vk_control, vk_menu, vk_escape):
            user32.keybd_event(vk, 0, 0, 0)
        for vk in (vk_escape, vk_menu, vk_control):
            user32.keybd_event(vk, 0, keyup, 0)
        assert fired.wait(2), "Ctrl+Alt+Esc did not reach the registered hotkey"
    finally:
        backend.stop()
