from __future__ import annotations

import copy
import json
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from backend.core.bus import EventBus
from backend.core.orchestrator import Orchestrator
from backend.core.schemas import ExecutionMode
from backend.core.state import AgentState
from backend.l4_memory.db import Database
from backend.l4_memory.session_db import SessionDB
from backend.l4_memory.skill_store import HashingEmbedder, SkillStore
from backend.l5_execution.mcp_files import FilesTools, build_files_server
from backend.l5_execution.mcp_manager import MCPManager
from backend.l6_verification.permission_gate import PermissionGate
from backend.l6_verification.undo_staging import UndoStaging


class SimulatedCrash(BaseException):
    pass


def call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"kind": "call", "calls": [(name, arguments)]}


def calls(*items: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    return {"kind": "call", "calls": list(items)}


def final(text: str) -> dict[str, Any]:
    return {"kind": "final", "text": text}


Reply = dict[str, Any] | Callable[[list[dict[str, Any]]], dict[str, Any]] | BaseException


class ScriptedPlanner:
    def __init__(self, *script: Reply) -> None:
        self.script = list(script)
        self.calls: list[list[dict[str, Any]]] = []
        self.tools: list[list[dict[str, Any]]] = []
        self._ids = 0

    async def complete(self, role, messages, *, session_id=None, tools=None, **kwargs):
        self.calls.append(copy.deepcopy(messages))
        self.tools.append(tools or [])
        if not self.script:
            raise AssertionError("planner was called but has no scripted reply left")
        reply = self.script.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            reply = reply(messages)
        if reply["kind"] == "final":
            return SimpleNamespace(text=reply["text"], tool_calls=[], route="fake")
        tool_calls = []
        for name, args in reply["calls"]:
            self._ids += 1
            raw = args if isinstance(args, str) else json.dumps(args)
            tool_calls.append({"id": f"tc{self._ids}", "name": name, "arguments": raw})
        return SimpleNamespace(text=reply.get("text", ""), tool_calls=tool_calls, route="fake")


@asynccontextmanager
async def agent_stack(
    root: Path,
    planner: Any,
    *,
    mode: ExecutionMode = ExecutionMode.AUTONOMOUS,
    max_steps: int = 30,
    extra_servers: dict[str, Any] | None = None,
    strategy: str = "step",
):
    ws = root / "ws"
    async with Database(root / "agent.db") as db, EventBus(db=db) as bus:
        state = AgentState(workspace_root=ws, mode=mode, bus=bus)
        state.ensure_workspace()
        state.bind_loop()
        gate = PermissionGate(state, bus=bus, timeout_s=2)
        manager = MCPManager(state=state, gate=gate, bus=bus)
        undo = UndoStaging(ws)
        manager.register("files", build_files_server(FilesTools(ws, undo=undo)))
        for namespace, server in (extra_servers or {}).items():
            manager.register(namespace, server)
        async with manager:
            sessions = SessionDB(db)
            sessions.attach(bus)
            skills = SkillStore(db, path=root / "skills", embedder=HashingEmbedder())
            await skills.start()
            orchestrator = Orchestrator(
                gateway=planner,
                manager=manager,
                sessions=sessions,
                state=state,
                skills=skills,
                bus=bus,
                max_steps=max_steps,
                strategy=strategy,
            )
            yield SimpleNamespace(
                db=db,
                bus=bus,
                state=state,
                gate=gate,
                manager=manager,
                sessions=sessions,
                skills=skills,
                orchestrator=orchestrator,
                undo=undo,
                ws=state.workspace_root,
                planner=planner,
            )
