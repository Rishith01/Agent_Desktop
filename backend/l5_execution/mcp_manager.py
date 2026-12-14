from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from fastmcp import Client, FastMCP

from backend.core.schemas import (
    AgentEvent,
    EventType,
    ExecutionMode,
    Layer,
    RiskTier,
    ToolCall,
    ToolResult,
)
from backend.core.state import HaltedError
from backend.l2_perception.grounding import HybridLocator
from backend.l2_perception.screen_capture import MssBackend, ScreenCapture
from backend.l2_perception.uia_tree import UIATree, WindowsUIABackend
from backend.l2_perception.vision_grounder import VisionGrounder
from backend.l5_execution.common import ACTION_META_KEY, TIER_META_KEY
from backend.l5_execution.mcp_browser import BrowserTools, build_browser_server
from backend.l5_execution.mcp_desktop import DesktopTools, PyAutoGUIBackend, build_desktop_server
from backend.l5_execution.mcp_files import FilesTools, build_files_server
from backend.l5_execution.mcp_shell import ShellTools, build_shell_server
from backend.l6_verification.loop_detector import LoopDetector
from backend.l6_verification.state_verifier import StateVerifier

if TYPE_CHECKING:
    from backend.core.bus import EventBus
    from backend.core.state import AgentState
    from backend.l3_reasoning.gateway import ModelGateway
    from backend.l6_verification.permission_gate import PermissionGate
    from backend.l6_verification.undo_staging import UndoStaging

logger = logging.getLogger(__name__)

_NAMESPACE_RE = re.compile(r"^[a-z][a-z0-9]{0,31}$")
_EVENT_OUTPUT_CHARS = 4000

Closer = Callable[[], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class ToolInfo:
    name: str
    namespace: str
    description: str
    input_schema: dict[str, Any]
    risk_tier: RiskTier

    def as_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


class MCPManager:
    def __init__(
        self,
        *,
        state: AgentState,
        gate: PermissionGate,
        bus: EventBus | None = None,
        profiles: Mapping[ExecutionMode, Collection[str]] | None = None,
        call_timeout_s: float = 900.0,
    ) -> None:
        self._state = state
        self._gate = gate
        self._bus = bus
        self._profiles = {ExecutionMode(m): set(ns) for m, ns in (profiles or {}).items()}
        self._call_timeout_s = call_timeout_s
        self._root = FastMCP("omnidesk")
        self._namespaces: list[str] = []
        self._closers: list[Closer] = []
        self._disabled: set[str] = set()
        self._client: Client | None = None
        self._catalog: dict[str, ToolInfo] | None = None
        self._catalog_lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    def register(self, namespace: str, server: FastMCP, *, on_close: Closer | None = None) -> None:
        if not _NAMESPACE_RE.match(namespace):
            raise ValueError(f"invalid namespace {namespace!r} (lowercase letters/digits only)")
        if namespace in self._namespaces:
            raise ValueError(f"namespace already registered: {namespace}")
        self._root.mount(server, namespace=namespace)
        self._namespaces.append(namespace)
        if on_close is not None:
            self._closers.append(on_close)
        self._catalog = None

    async def start(self) -> None:
        if self._client is None:
            client = Client(self._root)
            await client.__aenter__()
            self._client = client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.__aexit__(None, None, None)
            self._client = None
        for closer in reversed(self._closers):
            try:
                await closer()
            except Exception:
                logger.exception("tool server close failed")

    @property
    def registered(self) -> list[str]:
        return list(self._namespaces)

    def mounted(self) -> set[str]:
        allowed = self._profiles.get(self._state.mode)
        names = set(self._namespaces) if allowed is None else set(self._namespaces) & allowed
        return names - self._disabled

    def mount(self, namespace: str) -> None:
        self._require_namespace(namespace)
        self._disabled.discard(namespace)

    def unmount(self, namespace: str) -> None:
        self._require_namespace(namespace)
        self._disabled.add(namespace)

    async def tools(self) -> list[ToolInfo]:
        catalog = await self._load_catalog()
        mounted = self.mounted()
        return [info for info in catalog.values() if info.namespace in mounted]

    async def openai_tools(self) -> list[dict[str, Any]]:
        return [info.as_openai_tool() for info in await self.tools()]

    async def make_call(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolCall:
        catalog = await self._load_catalog()
        info = catalog.get(name)
        tier = info.risk_tier if info is not None else RiskTier.SENSITIVE
        return ToolCall(name=name, arguments=dict(arguments or {}), risk_tier=tier)

    async def call(
        self,
        call: ToolCall | str,
        arguments: Mapping[str, Any] | None = None,
        *,
        session_id: str | None = None,
        summary: str | None = None,
    ) -> ToolResult:
        if isinstance(call, str):
            call = await self.make_call(call, arguments)
        catalog = await self._load_catalog()
        info = catalog.get(call.name)
        if info is not None and call.risk_tier < info.risk_tier:
            call = call.model_copy(update={"risk_tier": info.risk_tier})

        await self._publish(EventType.TOOL_CALL_REQUESTED, session_id, call.id, call)
        if info is None or info.namespace not in self.mounted():
            state = "unknown" if info is None else "not mounted"
            return await self._finish(session_id, _failure(call, f"tool {call.name} is {state}"))

        outcome = await self._gate.request(call, session_id=session_id, summary=summary)
        if not outcome.approved:
            reason = f"permission denied ({outcome.decided_by})"
            return await self._finish(session_id, _failure(call, reason))
        return await self._finish(session_id, await self._execute(call))

    async def _execute(self, call: ToolCall) -> ToolResult:
        client = self._client
        if client is None:
            raise RuntimeError("MCPManager is not started")
        started = time.perf_counter()
        try:
            task = self._state.track(
                client.call_tool(
                    call.name,
                    call.arguments,
                    meta={ACTION_META_KEY: call.id},
                    raise_on_error=False,
                    timeout=self._call_timeout_s,
                ),
                name=f"tool:{call.name}",
            )
        except HaltedError:
            return _failure(call, "halted")
        try:
            result = await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            return _failure(call, "halted" if self._state.halted else "cancelled", started)
        duration = (time.perf_counter() - started) * 1000
        if result.is_error:
            return ToolResult(
                call_id=call.id,
                ok=False,
                error=_text(result) or "tool failed",
                duration_ms=duration,
            )
        output = result.data if result.data is not None else result.structured_content
        if output is None:
            output = _text(result)
        verified = output.get("verified") if isinstance(output, dict) else None
        return ToolResult(
            call_id=call.id,
            ok=True,
            output=output,
            duration_ms=duration,
            verified=verified if isinstance(verified, bool) else None,
        )

    async def _load_catalog(self) -> dict[str, ToolInfo]:
        async with self._catalog_lock:
            if self._catalog is None:
                client = self._client
                if client is None:
                    raise RuntimeError("MCPManager is not started")
                catalog: dict[str, ToolInfo] = {}
                for tool in await client.list_tools():
                    namespace = tool.name.split("_", 1)[0]
                    meta = tool.meta or {}
                    raw_tier = meta.get(TIER_META_KEY, RiskTier.SENSITIVE)
                    catalog[tool.name] = ToolInfo(
                        name=tool.name,
                        namespace=namespace,
                        description=tool.description or "",
                        input_schema=dict(tool.input_schema),
                        risk_tier=RiskTier(int(raw_tier)),
                    )
                self._catalog = catalog
            return self._catalog

    async def _finish(self, session_id: str | None, result: ToolResult) -> ToolResult:
        await self._publish(
            EventType.TOOL_RESULT,
            session_id,
            result.call_id,
            result.model_copy(update={"output": _event_output(result.output)}),
        )
        return result

    async def _publish(
        self, event_type: EventType, session_id: str | None, correlation_id: str, payload: Any
    ) -> None:
        if self._bus is None:
            return
        await self._bus.publish(
            AgentEvent(
                type=event_type,
                source=Layer.L5_EXECUTION,
                session_id=session_id,
                correlation_id=correlation_id,
                payload=payload,
            )
        )

    def _require_namespace(self, namespace: str) -> None:
        if namespace not in self._namespaces:
            raise KeyError(f"unknown namespace: {namespace}")


def _failure(call: ToolCall, error: str, started: float | None = None) -> ToolResult:
    duration = (time.perf_counter() - started) * 1000 if started is not None else 0.0
    return ToolResult(call_id=call.id, ok=False, error=error, duration_ms=duration)


def _event_output(output: Any) -> Any:
    if output is None or isinstance(output, bool | int | float):
        return output
    text = output if isinstance(output, str) else json.dumps(output, default=str)
    if len(text) <= _EVENT_OUTPUT_CHARS:
        return output
    return {"truncated": True, "preview": text[:_EVENT_OUTPUT_CHARS]}


def _text(result: Any) -> str:
    parts = [getattr(c, "text", "") for c in getattr(result, "content", None) or []]
    return "\n".join(p for p in parts if p)


def build_default_manager(
    *,
    state: AgentState,
    gate: PermissionGate,
    undo: UndoStaging,
    bus: EventBus | None = None,
    root: str | Path | None = None,
    headless: bool = True,
    profiles: Mapping[ExecutionMode, Collection[str]] | None = None,
    desktop: bool | None = None,
    gateway: ModelGateway | None = None,
) -> MCPManager:
    workspace = Path(root) if root is not None else state.workspace_root
    manager = MCPManager(state=state, gate=gate, bus=bus, profiles=profiles)
    manager.register("files", build_files_server(FilesTools(workspace, undo=undo)))
    manager.register("shell", build_shell_server(ShellTools(workspace, state=state)))
    browser = BrowserTools(workspace, undo=undo, headless=headless)
    manager.register("browser", build_browser_server(browser), on_close=browser.close)
    if desktop if desktop is not None else sys.platform == "win32":
        manager.register("desktop", build_desktop_server(_windows_desktop(state, bus, gateway)))
    return manager


def _windows_desktop(
    state: AgentState, bus: EventBus | None, gateway: ModelGateway | None
) -> DesktopTools:
    capture = ScreenCapture(MssBackend())
    uia = UIATree(WindowsUIABackend())
    grounder = VisionGrounder(gateway) if gateway is not None else None
    return DesktopTools(
        locator=HybridLocator(capture=capture, uia=uia, grounder=grounder),
        input_backend=PyAutoGUIBackend(),
        verifier=StateVerifier(capture=capture, uia=uia, bus=bus),
        loop=LoopDetector(bus=bus),
        state=state,
    )
