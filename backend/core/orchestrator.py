from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from backend.core.schemas import AgentEvent, EventType, Layer, RiskTier, ToolResult, new_id
from backend.core.state import HaltedError
from backend.l3_reasoning.gateway import GatewayError
from backend.l3_reasoning.usage_tracker import BudgetExceededError

if TYPE_CHECKING:
    from backend.core.bus import EventBus
    from backend.core.state import AgentState
    from backend.l3_reasoning.context_compactor import ContextCompactor
    from backend.l3_reasoning.gateway import ModelGateway
    from backend.l4_memory.session_db import Checkpoint, SessionDB
    from backend.l4_memory.skill_store import SkillStore
    from backend.l5_execution.mcp_manager import MCPManager

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are OmniDesk, an autonomous agent that operates the user's Windows PC.\n"
    "Workspace folder (files and shell tools are limited to it): {workspace}\n"
    "Execution mode: {mode}.\n"
    "Work step by step with the tools. Call one tool at a time and read its result before "
    "deciding the next step. Desktop actions report state_changed: if it is false the action "
    "probably failed silently, so try a different approach rather than repeating it. If a "
    "result says loop_detected, stop repeating that action.\n"
    "When the task is finished, or cannot be done, reply with a short final answer and no tool "
    "call."
)
INTERRUPTED_NOTE = (
    "interrupted: the agent stopped while this tool was running, so its effect is unknown. "
    "Check the current state before running it again."
)
NOT_RUN_NOTE = "not executed: the agent stopped before running this tool. Call it again if needed."
MAX_TOOL_TEXT = 20_000

RunStatus = Literal["completed", "failed", "halted"]


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    status: RunStatus
    text: str
    steps: int
    plan_source: str
    planner_calls: int
    error: str | None = None


@dataclass
class _Ctx:
    run_id: str
    goal: str
    session_id: str | None
    messages: list[dict[str, Any]]
    step: int
    executed: list[dict[str, Any]] = field(default_factory=list)
    planner_calls: int = 0
    plan_source: str = "planner"
    learnable: bool = True


class Orchestrator:
    def __init__(
        self,
        *,
        gateway: ModelGateway,
        manager: MCPManager,
        sessions: SessionDB,
        state: AgentState,
        skills: SkillStore | None = None,
        bus: EventBus | None = None,
        compactor: ContextCompactor | None = None,
        role: str = "planner",
        max_steps: int = 30,
        learn_skills: bool = True,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.gateway = gateway
        self.manager = manager
        self.sessions = sessions
        self.state = state
        self.skills = skills
        self.bus = bus
        self.compactor = compactor
        self.role = role
        self.max_steps = max_steps
        self.learn_skills = learn_skills
        self.system_prompt = system_prompt

    async def run(self, goal: str, *, session_id: str | None = None) -> RunResult:
        goal = goal.strip()
        if not goal:
            raise ValueError("goal must not be empty")
        self.state.check_halt()
        session_id = session_id if session_id is not None else self.state.session_id
        system = self.system_prompt.format(
            workspace=self.state.workspace_root, mode=self.state.mode.value
        )
        context = [{"role": "system", "content": system}, {"role": "user", "content": goal}]
        run_id = await self.sessions.create_run(goal, context=context, session_id=session_id)
        await self._publish(EventType.USER_INPUT, session_id, run_id, {"text": goal})
        ctx = _Ctx(run_id=run_id, goal=goal, session_id=session_id, messages=context, step=1)
        return await self._drive(ctx, allow_skill=True)

    async def resume(self, run_id: str) -> RunResult:
        run = await self.sessions.get_run(run_id)
        if run is None:
            raise LookupError(f"unknown run {run_id}")
        if run.status != "running":
            raise ValueError(f"run {run_id} is {run.status}, not resumable")
        self.state.check_halt()
        checkpoints = await self.sessions.checkpoints(run_id)
        snapshots = [c for c in checkpoints if c.messages is not None]
        messages = list(snapshots[-1].messages) if snapshots else list(run.context)
        messages = await self._repair(run_id, messages, checkpoints)
        next_step = max((c.step for c in checkpoints), default=0) + 1
        ctx = _Ctx(
            run_id=run_id,
            goal=run.goal,
            session_id=run.session_id,
            messages=messages,
            step=next_step,
            plan_source=run.plan_source,
            learnable=False,
        )
        logger.info("resuming run %s at step %d", run_id, next_step)
        return await self._drive(ctx, allow_skill=False)

    async def _drive(self, ctx: _Ctx, *, allow_skill: bool) -> RunResult:
        try:
            if allow_skill and self.skills is not None:
                finished = await self._replay_skill(ctx)
                if finished is not None:
                    return finished
            return await self._plan(ctx)
        except HaltedError as exc:
            return await self._finish(ctx, "halted", "", str(exc))
        except asyncio.CancelledError:
            if self.state.halted:
                await asyncio.shield(self._finish(ctx, "halted", "", "emergency halt"))
            raise
        except (GatewayError, BudgetExceededError) as exc:
            return await self._finish(ctx, "failed", "", str(exc))

    async def _replay_skill(self, ctx: _Ctx) -> RunResult | None:
        assert self.skills is not None
        match = await self.skills.match(ctx.goal)
        if match is None:
            return None
        skill = match.skill
        ctx.plan_source = "skill"
        await self.sessions.set_plan_source(ctx.run_id, "skill", skill.id)
        for index, spec in enumerate(match.steps, start=1):
            self.state.check_halt()
            call_id = new_id()
            ctx.messages.append(
                _assistant_calls(None, [(call_id, spec["tool"], spec["arguments"])])
            )
            result = await self._execute(ctx, call_id, spec["tool"], spec["arguments"])
            failure = _replay_failure(result)
            if failure is not None:
                await self.skills.record_use(skill.id, ok=False)
                ctx.plan_source = "skill+planner"
                await self.sessions.set_plan_source(ctx.run_id, ctx.plan_source, skill.id)
                ctx.messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"A saved skill was replayed for this goal and step {index} "
                            f"({spec['tool']}) failed: {failure}. Continue from the current state."
                        ),
                    }
                )
                return None
        await self.skills.record_use(skill.id, ok=True)
        text = f"Done by replaying a saved skill ({len(match.steps)} steps)."
        ctx.messages.append({"role": "assistant", "content": text})
        return await self._finish(ctx, "completed", text)

    async def _plan(self, ctx: _Ctx) -> RunResult:
        while True:
            self.state.check_halt()
            if ctx.step > self.max_steps:
                return await self._finish(ctx, "failed", "", f"step limit {self.max_steps} reached")
            messages = ctx.messages
            if self.compactor is not None:
                messages = await self.compactor.compact(messages)
            tools = await self.manager.openai_tools()
            result = await self.gateway.complete(
                self.role, messages, session_id=ctx.session_id, tools=tools
            )
            ctx.planner_calls += 1
            calls = [_normalize_call(c) for c in result.tool_calls or []]
            if not calls:
                text = (result.text or "").strip()
                ctx.messages.append({"role": "assistant", "content": text})
                if self.learn_skills and ctx.learnable and ctx.plan_source == "planner":
                    await self._learn(ctx)
                return await self._finish(ctx, "completed", text)

            ctx.messages.append(
                _assistant_calls(result.text or None, [(c[0], c[1], c[2]) for c in calls])
            )
            images: list[dict[str, Any]] = []
            for call_id, name, raw_args in calls:
                arguments, parse_error = _parse_arguments(raw_args)
                if parse_error is not None:
                    ctx.messages.append(_tool_message(call_id, {"ok": False, "error": parse_error}))
                    continue
                result_obj = await self._execute(ctx, call_id, name, arguments, images)
                if result_obj.error == "halted":
                    self.state.check_halt()
            ctx.messages.extend(images)

    async def _execute(
        self,
        ctx: _Ctx,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
        images: list[dict[str, Any]] | None = None,
    ) -> ToolResult:
        call = (await self.manager.make_call(name, arguments)).model_copy(update={"id": call_id})
        step = ctx.step
        await self.sessions.step_started(ctx.run_id, step, call, ctx.messages)
        result = await self.manager.call(call, session_id=ctx.session_id)
        content, image = _render_result(name, result)
        ctx.messages.append(_tool_message(call_id, content))
        if image is not None:
            if images is not None:
                images.append(image)
            else:
                ctx.messages.append(image)
        await self.sessions.step_done(ctx.run_id, step, result, ctx.messages)
        await self._publish(
            EventType.CHECKPOINT_SAVED,
            ctx.session_id,
            ctx.run_id,
            {"run_id": ctx.run_id, "step": step, "tool": name, "ok": result.ok},
        )
        if result.ok:
            ctx.executed.append({"tool": name, "arguments": arguments, "tier": int(call.risk_tier)})
        ctx.step += 1
        return result

    async def _learn(self, ctx: _Ctx) -> None:
        if self.skills is None:
            return
        steps = [
            {"tool": s["tool"], "arguments": s["arguments"]}
            for s in ctx.executed
            if s["tier"] > RiskTier.READ_ONLY
        ]
        if not steps:
            return
        try:
            skill = await self.skills.learn(ctx.goal, steps)
        except Exception:
            logger.exception("failed to learn a skill from run %s", ctx.run_id)
            return
        if skill is not None:
            logger.info("learned skill %s: %s", skill.id, skill.goal_template)

    async def _repair(
        self, run_id: str, messages: list[dict[str, Any]], checkpoints: list[Checkpoint]
    ) -> list[dict[str, Any]]:
        by_call = {c.call_id: c for c in checkpoints}
        answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
        requested: set[str] = set()
        for message in messages:
            for tc in message.get("tool_calls") or []:
                requested.add(tc["id"])
                if tc["id"] in answered:
                    continue
                cp = by_call.get(tc["id"])
                note = (
                    INTERRUPTED_NOTE if cp is not None and cp.status == "started" else NOT_RUN_NOTE
                )
                messages.append(_tool_message(tc["id"], {"ok": False, "error": note}))
        orphans = [c for c in checkpoints if c.status == "started" and c.call_id not in requested]
        for cp in orphans:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Note: before a restart the agent began {cp.tool_name} "
                        f"{json.dumps(cp.arguments)}, but it was {INTERRUPTED_NOTE}"
                    ),
                }
            )
        for cp in checkpoints:
            if cp.status == "started":
                await self.sessions.mark_interrupted(run_id, cp.step)
        return messages

    async def _finish(
        self, ctx: _Ctx, status: RunStatus, text: str, error: str | None = None
    ) -> RunResult:
        await self.sessions.finish_run(ctx.run_id, status, result_text=text or None, error=error)
        if text:
            await self._publish(
                EventType.ASSISTANT_MESSAGE, ctx.session_id, ctx.run_id, {"text": text}
            )
        return RunResult(
            run_id=ctx.run_id,
            status=status,
            text=text,
            steps=ctx.step - 1,
            plan_source=ctx.plan_source,
            planner_calls=ctx.planner_calls,
            error=error,
        )

    async def _publish(
        self, event_type: EventType, session_id: str | None, run_id: str, payload: dict[str, Any]
    ) -> None:
        if self.bus is None:
            return
        await self.bus.publish(
            AgentEvent(
                type=event_type,
                source=Layer.CORE,
                session_id=session_id,
                correlation_id=run_id,
                payload=payload,
            )
        )


def _normalize_call(raw: dict[str, Any]) -> tuple[str, str, str]:
    call_id = raw.get("id") or f"call_{new_id()[:12]}"
    return call_id, str(raw.get("name") or ""), raw.get("arguments") or "{}"


def _parse_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(raw, dict):
        return raw, None
    try:
        value = json.loads(raw) if raw else {}
    except (TypeError, json.JSONDecodeError) as exc:
        return {}, f"invalid JSON arguments: {exc}"
    if not isinstance(value, dict):
        return {}, "tool arguments must be a JSON object"
    return value, None


def _assistant_calls(text: str | None, calls: list[tuple[str, str, Any]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": text,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                },
            }
            for call_id, name, args in calls
        ],
    }


def _tool_message(call_id: str, content: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(content, ensure_ascii=False, default=str)
    if len(text) > MAX_TOOL_TEXT:
        text = text[:MAX_TOOL_TEXT] + "…(truncated)"
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def _render_result(name: str, result: ToolResult) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if not result.ok:
        return {"ok": False, "error": result.error}, None
    output = result.output
    image = None
    if isinstance(output, dict) and isinstance(output.get("png_base64"), str):
        output = {**output, "png_base64": "[screenshot attached in the next message]"}
        image = {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Screenshot returned by {name}:"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + result.output["png_base64"]},
                },
            ],
        }
    return {"ok": True, "output": output}, image


def _replay_failure(result: ToolResult) -> str | None:
    if not result.ok:
        return result.error or "tool failed"
    output = result.output
    if isinstance(output, dict):
        if output.get("loop_detected"):
            return "loop detected"
        if output.get("state_changed") is False:
            return "the action had no visible effect"
    return None
