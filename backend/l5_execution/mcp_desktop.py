from __future__ import annotations

import asyncio
import base64
import logging
import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol

from fastmcp import Context, FastMCP
from pydantic import Field

from backend.core.schemas import RiskTier
from backend.l2_perception.geometry import NORM_MAX, Rect, ensure_dpi_awareness
from backend.l2_perception.grounding import HybridLocator, Target
from backend.l5_execution.common import action_id_from, tier_meta
from backend.l6_verification.loop_detector import LoopDetectedError, LoopDetector
from backend.l6_verification.state_verifier import StateVerifier, Verdict

if TYPE_CHECKING:
    from backend.core.state import AgentState
    from backend.l2_perception.screen_capture import ScreenCapture

logger = logging.getLogger(__name__)

Norm = Annotated[int, Field(ge=0, le=NORM_MAX)]
Button = Literal["left", "right", "middle"]
READ_ONLY = {"readOnlyHint": True}

KEY_ALIASES = {
    "control": "ctrl",
    "windows": "win",
    "winleft": "win",
    "winright": "win",
    "super": "win",
    "cmd": "win",
    "command": "win",
    "meta": "win",
    "escape": "esc",
    "delete": "del",
    "return": "enter",
    "option": "alt",
}
BLOCKED_HOTKEYS = (
    frozenset({"ctrl", "alt", "del"}),
    frozenset({"ctrl", "alt", "esc"}),
    frozenset({"win", "l"}),
)


class InputBackend(Protocol):
    def click(self, x: int, y: int, *, button: str, clicks: int) -> None: ...

    def type_text(self, text: str) -> None: ...

    def hotkey(self, keys: Sequence[str]) -> None: ...

    def scroll(self, amount: int, x: int, y: int) -> None: ...


class PyAutoGUIBackend:
    def __init__(self, *, pause_s: float = 0.05, type_interval_s: float = 0.01) -> None:
        if sys.platform == "win32":
            ensure_dpi_awareness()
        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = pause_s
        self._gui = pyautogui
        self._interval = type_interval_s

    def click(self, x: int, y: int, *, button: str, clicks: int) -> None:
        self._gui.click(x=x, y=y, clicks=clicks, interval=0.08, button=button)

    def type_text(self, text: str) -> None:
        if text.isascii():
            self._gui.write(text, interval=self._interval)
            return
        if sys.platform != "win32":
            raise ValueError("typing non-ASCII text needs Windows clipboard paste")
        from backend.core.winutil import paste_text

        paste_text(text)

    def hotkey(self, keys: Sequence[str]) -> None:
        unknown = [k for k in keys if k not in self._gui.KEYBOARD_KEYS]
        if unknown:
            raise ValueError(f"unknown keys: {unknown}")
        self._gui.hotkey(*keys)

    def scroll(self, amount: int, x: int, y: int) -> None:
        self._gui.scroll(amount, x=x, y=y)


def normalize_keys(keys: Sequence[str]) -> list[str]:
    normalized = [KEY_ALIASES.get(k.strip().lower(), k.strip().lower()) for k in keys]
    if not normalized or any(not k for k in normalized):
        raise ValueError("keys must be a non-empty list of key names")
    if frozenset(normalized) in BLOCKED_HOTKEYS:
        raise PermissionError(f"blocked hotkey: {'+'.join(normalized)}")
    return normalized


class DesktopTools:
    def __init__(
        self,
        *,
        locator: HybridLocator,
        input_backend: InputBackend,
        verifier: StateVerifier,
        loop: LoopDetector,
        state: AgentState | None = None,
        click_radius: int = 24,
    ) -> None:
        self.locator = locator
        self.input = input_backend
        self.verifier = verifier
        self.loop = loop
        self.state = state
        self.click_radius = click_radius

    @property
    def capture(self) -> ScreenCapture:
        return self.locator.capture

    async def screenshot(self, max_side: int = 1600) -> dict[str, Any]:
        frame = await self.capture.agrab()
        png = await asyncio.to_thread(frame.to_png, max_side)
        g = frame.geometry
        return {
            "png_base64": base64.b64encode(png).decode("ascii"),
            "screen": {"width": g.width, "height": g.height, "scale": g.scale},
            "coordinates": "0-1000 grid over the primary monitor",
        }

    async def ui_tree(self, query: str | None = None, max_elements: int = 150) -> dict[str, Any]:
        if not self.locator.uia.available:
            return {"available": False, "elements": []}
        snapshot = await self.locator.uia.snapshot()
        if snapshot is None:
            return {"available": False, "elements": []}
        geometry = await self.capture.ageometry()
        if query:
            elements = await self.locator.uia.find(query, snapshot=snapshot, limit=max_elements)
        else:
            elements = [
                e
                for e in snapshot.elements
                if not e.rect.is_empty and not e.offscreen and (e.name or e.interactive)
            ][:max_elements]
        return {
            "available": True,
            "window": snapshot.window,
            "elements": [e.as_dict(geometry) for e in elements],
            "truncated": snapshot.truncated or len(snapshot.elements) > len(elements),
        }

    async def find(self, target: str, control_type: str | None = None) -> dict[str, Any]:
        found = await self.locator.locate(target, control_type=control_type, session_id=self._sid)
        geometry = await self.capture.ageometry()
        return found.as_dict(geometry)

    async def click(
        self,
        *,
        target: str | None = None,
        x: int | None = None,
        y: int | None = None,
        control_type: str | None = None,
        button: str = "left",
        double: bool = False,
        action_id: str | None = None,
    ) -> dict[str, Any]:
        args = {"target": target, "x": x, "y": y, "button": button, "double": double}
        aim = await self._aim(target, x, y, control_type)
        px, py = aim.point

        def do() -> None:
            self.input.click(px, py, button=button, clicks=2 if double else 1)

        return await self._act("desktop_click", args, do, aim, action_id)

    async def type_text(
        self,
        text: str,
        *,
        target: str | None = None,
        x: int | None = None,
        y: int | None = None,
        press_enter: bool = False,
        action_id: str | None = None,
    ) -> dict[str, Any]:
        if not text:
            raise ValueError("text must not be empty")
        args = {"text": text, "target": target, "x": x, "y": y, "enter": press_enter}
        aim = await self._aim(target, x, y, None) if (target or x is not None) else None

        def do() -> None:
            if aim is not None:
                self.input.click(*aim.point, button="left", clicks=1)
            self.input.type_text(text)
            if press_enter:
                self.input.hotkey(["enter"])

        return await self._act("desktop_type", args, do, aim, action_id)

    async def hotkey(self, keys: Sequence[str], *, action_id: str | None = None) -> dict[str, Any]:
        normalized = normalize_keys(keys)
        return await self._act(
            "desktop_hotkey",
            {"keys": "+".join(normalized)},
            lambda: self.input.hotkey(normalized),
            None,
            action_id,
        )

    async def scroll(
        self,
        amount: int,
        *,
        target: str | None = None,
        x: int | None = None,
        y: int | None = None,
        action_id: str | None = None,
    ) -> dict[str, Any]:
        if amount == 0:
            raise ValueError("amount must not be zero")
        aim = await self._aim(
            target, x if x is not None else 500, y if y is not None else 500, None
        )
        px, py = aim.point
        args = {"amount": amount, "target": target, "x": x, "y": y}
        return await self._act(
            "desktop_scroll", args, lambda: self.input.scroll(amount, px, py), aim, action_id
        )

    @property
    def _sid(self) -> str | None:
        return self.state.session_id if self.state is not None else None

    async def _aim(
        self, target: str | None, x: int | None, y: int | None, control_type: str | None
    ) -> Target:
        if target:
            return await self.locator.locate(
                target, control_type=control_type, session_id=self._sid
            )
        if x is None or y is None:
            raise ValueError("give either a target description or both x and y (0-1000)")
        return await self.locator.at(x, y)

    async def _act(
        self,
        name: str,
        args: dict[str, Any],
        action: Callable[[], None],
        aim: Target | None,
        action_id: str | None,
    ) -> dict[str, Any]:
        if self.loop.is_blocked(name, args):
            raise LoopDetectedError(
                f"{name} with these arguments already failed repeatedly; try a different approach"
            )
        if self.state is not None:
            self.state.check_halt()
        region = aim.rect if aim is not None and aim.rect is not None else None
        if aim is not None and region is None:
            region = Rect.around(*aim.point, self.click_radius)
        _, verdict = await self.verifier.verify(
            lambda: asyncio.to_thread(action),
            region=region,
            description=name,
            session_id=self._sid,
            correlation_id=action_id,
        )
        loop = await self.loop.record(
            name, args, changed=verdict.changed, session_id=self._sid, correlation_id=action_id
        )
        geometry = await self.capture.ageometry()
        return _report(verdict, loop.looping, loop.reason, aim.as_dict(geometry) if aim else None)


def _report(
    verdict: Verdict, looping: bool, loop_reason: str | None, target: dict[str, Any] | None
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "state_changed": verdict.changed,
        "evidence": list(verdict.reasons),
        "loop_detected": looping,
    }
    if verdict.changed is False:
        report["warning"] = "no visible change after the action; it may have silently failed"
    if looping:
        report["loop_reason"] = loop_reason
    if target is not None:
        report["target"] = target
    return report


def build_desktop_server(tools: DesktopTools) -> FastMCP:
    mcp = FastMCP("desktop", instructions="See and control the Windows desktop (primary monitor).")

    @mcp.tool(name="screenshot", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    async def screenshot(max_side: int = 1600) -> dict[str, Any]:
        """Capture the primary monitor as a base64 PNG (coordinates use a 0-1000 grid)."""
        return await tools.screenshot(max_side)

    @mcp.tool(name="ui_tree", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    async def ui_tree(query: str | None = None, max_elements: int = 150) -> dict[str, Any]:
        """List foreground-window UI elements with 0-1000 boxes; optionally filter by text."""
        return await tools.ui_tree(query, max_elements)

    @mcp.tool(name="find", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    async def find(target: str, control_type: str | None = None) -> dict[str, Any]:
        """Locate an element by description (UI Automation first, vision model as fallback)."""
        return await tools.find(target, control_type)

    @mcp.tool(name="click", meta=tier_meta(RiskTier.STANDARD))
    async def click(
        target: str | None = None,
        x: Norm | None = None,
        y: Norm | None = None,
        control_type: str | None = None,
        button: Button = "left",
        double: bool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Click a described element or x,y on the 0-1000 grid; reports if nothing changed."""
        return await tools.click(
            target=target,
            x=x,
            y=y,
            control_type=control_type,
            button=button,
            double=double,
            action_id=action_id_from(ctx),
        )

    @mcp.tool(name="type", meta=tier_meta(RiskTier.STANDARD))
    async def type_text(
        text: str,
        target: str | None = None,
        x: Norm | None = None,
        y: Norm | None = None,
        press_enter: bool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Type text, optionally clicking a target first to focus it."""
        return await tools.type_text(
            text, target=target, x=x, y=y, press_enter=press_enter, action_id=action_id_from(ctx)
        )

    @mcp.tool(name="hotkey", meta=tier_meta(RiskTier.STANDARD))
    async def hotkey(keys: list[str], ctx: Context | None = None) -> dict[str, Any]:
        """Press a key combination, e.g. ["ctrl", "s"]."""
        return await tools.hotkey(keys, action_id=action_id_from(ctx))

    @mcp.tool(name="scroll", meta=tier_meta(RiskTier.STANDARD))
    async def scroll(
        amount: int,
        target: str | None = None,
        x: Norm | None = None,
        y: Norm | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Scroll (positive = up) over a target or x,y (default: screen centre)."""
        return await tools.scroll(amount, target=target, x=x, y=y, action_id=action_id_from(ctx))

    return mcp
