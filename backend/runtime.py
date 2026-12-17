from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from backend.core.bus import EventBus
from backend.core.kill_switch import KillSwitch, NullHotkeyBackend
from backend.core.orchestrator import Orchestrator
from backend.core.schemas import EventType, ExecutionMode
from backend.core.settings import Settings
from backend.core.state import AgentState
from backend.l3_reasoning.context_compactor import ContextCompactor
from backend.l3_reasoning.gateway import ModelGateway
from backend.l3_reasoning.key_vault import KeyVault
from backend.l3_reasoning.usage_tracker import UsageTracker
from backend.l4_memory.db import Database
from backend.l4_memory.session_db import SessionDB
from backend.l4_memory.skill_store import Embedder, HashingEmbedder, OllamaEmbedder, SkillStore
from backend.l5_execution.mcp_manager import MCPManager, build_default_manager
from backend.l6_verification.permission_gate import PermissionGate
from backend.l6_verification.undo_staging import UndoStaging

logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    settings: Settings
    db: Database
    bus: EventBus
    state: AgentState
    kill_switch: KillSwitch
    vault: KeyVault
    tracker: UsageTracker
    gateway: Any
    gate: PermissionGate
    undo: UndoStaging
    manager: MCPManager
    sessions: SessionDB
    skills: SkillStore
    orchestrator: Orchestrator


async def choose_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hash":
        return HashingEmbedder()
    ollama = OllamaEmbedder(settings.embed_model, base_url=settings.ollama_base_url)
    if settings.embedder == "ollama":
        return ollama
    try:
        import httpx

        async with httpx.AsyncClient(timeout=1.5) as client:
            response = await client.get(f"{ollama.base_url}/api/tags")
            response.raise_for_status()
            names = {m.get("name", "") for m in response.json().get("models", [])}
    except Exception:
        logger.info("Ollama not reachable; using the built-in hashing embedder for skills")
        return HashingEmbedder()
    if any(n == settings.embed_model or n.startswith(settings.embed_model + ":") for n in names):
        return ollama
    logger.info("Ollama has no %s model; using the hashing embedder", settings.embed_model)
    return HashingEmbedder()


@asynccontextmanager
async def open_runtime(
    settings: Settings,
    *,
    gateway: Any = None,
    mode: ExecutionMode | None = None,
    hotkey: bool = True,
    desktop: bool | None = None,
    headless: bool = True,
    embedder: Embedder | None = None,
    session_title: str = "cli",
    vault: KeyVault | None = None,
    completion_fn: Any = None,
) -> AsyncIterator[Runtime]:
    async with AsyncExitStack() as stack:
        db = await stack.enter_async_context(Database(settings.db_path))
        bus = await stack.enter_async_context(EventBus(db=db, ephemeral=[EventType.THOUGHT_CHUNK]))
        state = AgentState(
            workspace_root=settings.workspace_root, mode=mode or settings.default_mode, bus=bus
        )
        state.ensure_workspace()
        state.bind_loop()
        state.session_id = await db.create_session(
            title=session_title, mode=state.mode, workspace=state.workspace_root
        )

        kill_switch = KillSwitch(state, bus=bus, backend=None if hotkey else NullHotkeyBackend())
        await kill_switch.start()
        stack.push_async_callback(kill_switch.stop)

        vault = vault or KeyVault()
        tracker = UsageTracker(db, daily_budget_usd=settings.daily_budget_usd, bus=bus)
        if gateway is None:
            gateway = ModelGateway.from_config(
                settings.models_config,
                vault=vault,
                tracker=tracker,
                bus=bus,
                state=state,
                completion_fn=completion_fn,
            )
            warm = asyncio.get_running_loop().create_task(gateway.warmup())
            stack.push_async_callback(_cancel, warm)

        gate = PermissionGate(state, bus=bus)
        undo = UndoStaging(state.workspace_root)
        manager = build_default_manager(
            state=state,
            gate=gate,
            undo=undo,
            bus=bus,
            headless=headless,
            desktop=desktop,
            gateway=gateway,
        )
        await stack.enter_async_context(manager)

        sessions = SessionDB(db)
        sessions.attach(bus)
        skills = SkillStore(
            db,
            path=settings.data_dir / "skills",
            embedder=embedder or await choose_embedder(settings),
        )
        await skills.start()

        compactor = None
        if isinstance(gateway, ModelGateway) and "compactor" in gateway.roles:
            compactor = ContextCompactor.from_gateway(gateway)
        orchestrator = Orchestrator(
            gateway=gateway,
            manager=manager,
            sessions=sessions,
            state=state,
            skills=skills,
            bus=bus,
            compactor=compactor,
            strategy=settings.reasoning,
        )
        yield Runtime(
            settings=settings,
            db=db,
            bus=bus,
            state=state,
            kill_switch=kill_switch,
            vault=vault,
            tracker=tracker,
            gateway=gateway,
            gate=gate,
            undo=undo,
            manager=manager,
            sessions=sessions,
            skills=skills,
            orchestrator=orchestrator,
        )


async def _cancel(task: asyncio.Task[Any]) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
