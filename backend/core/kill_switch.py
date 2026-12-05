from __future__ import annotations

import asyncio
import logging
import sys
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from backend.core.schemas import AgentEvent, EmergencyHalt, EventType, Layer

if TYPE_CHECKING:
    from backend.core.bus import EventBus
    from backend.core.state import AgentState, HaltInfo

logger = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_ESCAPE = 0x1B
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
WM_USER = 0x0400
PM_NOREMOVE = 0x0000


class HotkeyBackend(Protocol):
    def start(self, callback: Callable[[], None]) -> None: ...

    def stop(self) -> None: ...


class NullHotkeyBackend:
    def start(self, callback: Callable[[], None]) -> None:
        logger.warning("no global hotkey backend on %s; kill switch is API-only", sys.platform)

    def stop(self) -> None:
        return None


class Win32HotkeyBackend:
    def __init__(
        self,
        *,
        modifiers: int = MOD_CONTROL | MOD_ALT,
        vk: int = VK_ESCAPE,
        hotkey_id: int = 0xBEEF,
    ) -> None:
        if sys.platform != "win32":
            raise OSError("Win32HotkeyBackend requires Windows")
        self._modifiers = modifiers | MOD_NOREPEAT
        self._vk = vk
        self._hotkey_id = hotkey_id
        self._callback: Callable[[], None] | None = None
        self._thread: threading.Thread | None = None
        self._thread_id = 0
        self._ready = threading.Event()
        self._error: BaseException | None = None

    def start(self, callback: Callable[[], None]) -> None:
        if self._thread is not None:
            return
        self._callback = callback
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run, name="omnidesk-killswitch", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise TimeoutError("hotkey thread did not start")
        if self._error is not None:
            self._thread.join(timeout=1)
            self._thread = None
            raise self._error

    def stop(self) -> None:
        if self._thread is None:
            return
        user32 = _user32()
        if self._thread_id:
            user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        self._thread.join(timeout=2)
        self._thread = None
        self._thread_id = 0

    def _run(self) -> None:
        import ctypes
        from ctypes import wintypes

        user32 = _user32()
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, WM_USER, WM_USER, PM_NOREMOVE)
        self._thread_id = kernel32.GetCurrentThreadId()
        if not user32.RegisterHotKey(None, self._hotkey_id, self._modifiers, self._vk):
            err = ctypes.get_last_error()
            self._error = OSError(err, f"RegisterHotKey failed (is the hotkey taken?): {err}")
            self._ready.set()
            return
        self._ready.set()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == self._hotkey_id:
                    callback = self._callback
                    if callback is None:
                        continue
                    try:
                        callback()
                    except Exception:
                        logger.exception("kill switch callback failed")
        finally:
            user32.UnregisterHotKey(None, self._hotkey_id)


def _user32() -> Any:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL
    user32.GetMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.GetMessageW.restype = wintypes.BOOL
    user32.PeekMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.PeekMessageW.restype = wintypes.BOOL
    user32.PostThreadMessageW.argtypes = [
        wintypes.DWORD,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.PostThreadMessageW.restype = wintypes.BOOL
    return user32


def default_backend() -> HotkeyBackend:
    if sys.platform == "win32":
        return Win32HotkeyBackend()
    return NullHotkeyBackend()


class KillSwitch:
    def __init__(
        self,
        state: AgentState,
        *,
        bus: EventBus | None = None,
        backend: HotkeyBackend | None = None,
    ) -> None:
        self._state = state
        self._bus = bus
        self._backend = backend
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: set[asyncio.Task[Any]] = set()
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._loop = asyncio.get_running_loop()
        self._state.bind_loop(self._loop)
        if self._backend is None:
            self._backend = default_backend()
        self._backend.start(self.trigger)
        self._started = True

    async def stop(self) -> None:
        if self._backend is not None and self._started:
            self._backend.stop()
        self._started = False
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)

    def trigger(self, reason: str = "hotkey", *, triggered_by: str = "kill_switch") -> bool:
        if not self._state.halt(reason, triggered_by=triggered_by):
            return False
        info = self._state.halt_info
        loop = self._loop
        if self._bus is not None and info is not None and loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._publish, info)
            except RuntimeError:
                logger.warning("event loop closed; EMERGENCY_HALT not published")
        return True

    def _publish(self, info: HaltInfo) -> None:
        assert self._bus is not None
        event = AgentEvent(
            type=EventType.EMERGENCY_HALT,
            source=Layer.CORE,
            session_id=self._state.session_id,
            timestamp=info.at,
            payload=EmergencyHalt(reason=info.reason, triggered_by=info.triggered_by),
        )
        task = asyncio.get_running_loop().create_task(self._bus.publish(event))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
