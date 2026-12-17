from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from backend.core.schemas import AgentEvent, EventType, Layer, RiskTier, ToolResult, new_id
from backend.core.state import HaltedError
from backend.l3_reasoning import reasoning as R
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
Strategy = Literal["pipeline", "step"]
MAX_REPAIRS = 2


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
    records: list[R.StepRecord] = field(default_factory=list)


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
        strategy: Strategy = "step",
    ) -> None:
        self.gateway = gateway
        self.manager = manager
        self.sessions = sessions
        self.state = state
        self._stop_reason: str | None = None
        self.skills = skills
        self.bus = bus
        self.compactor = compactor
        self.role = role
        self.max_steps = max_steps
        self.learn_skills = learn_skills
        self.system_prompt = system_prompt
        self.strategy = strategy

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

    def request_stop(self, reason: str) -> None:
        self._stop_reason = reason

    async def _drive(self, ctx: _Ctx, *, allow_skill: bool) -> RunResult:
        try:
            if allow_skill and self.skills is not None:
                finished = await self._replay_skill(ctx)
                if finished is not None:
                    return finished
            if self.strategy == "pipeline" and ctx.plan_source == "planner" and ctx.step == 1:
                return await self._pipeline(ctx)
            return await self._plan(ctx)
        except HaltedError as exc:
            return await self._finish(ctx, "halted", "", str(exc))
        except asyncio.CancelledError:
            reason = "emergency halt" if self.state.halted else self._stop_reason
            self._stop_reason = None
            if reason:
                await asyncio.shield(self._finish(ctx, "halted", "", reason))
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

    def _role(self, *names: str) -> str:
        has_role = getattr(self.gateway, "has_role", None)
        for name in names:
            if has_role is None or has_role(name):
                return name
        return self.role

    def _fill(self, template: str, catalog: str) -> str:
        return template.format(
            workspace=self.state.workspace_root, mode=self.state.mode.value, catalog=catalog
        )

    async def _ask(
        self, ctx: _Ctx, role: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> Any:
        self.state.check_halt()
        result = await self.gateway.complete(role, messages, session_id=ctx.session_id, **kwargs)
        ctx.planner_calls += 1
        return result

    async def _publish_plan(self, ctx: _Ctx, stage: str, plan: R.Plan, note: str = "") -> None:
        await self._publish(
            EventType.PLAN_UPDATED,
            ctx.session_id,
            ctx.run_id,
            {
                "stage": stage,
                "understanding": plan.understanding,
                "note": note,
                "steps": [
                    {"tool": st.tool, "instruction": st.instruction, "expect": st.expect}
                    for st in plan.steps
                ],
            },
        )

    async def _pipeline(self, ctx: _Ctx) -> RunResult:
        tools = await self.manager.tools()
        catalog = R.catalog_text(tools)
        known = {t.name for t in tools}
        tiers = {t.name: int(t.risk_tier) for t in tools}
        schemas = {t.name: t.as_openai_tool() for t in tools}

        try:
            plan = await self._make_plan(ctx, catalog, known)
        except R.PlanParseError as exc:
            logger.info("planner output unusable (%s); working step by step", exc)
            return await self._plan(ctx)
        if plan.mode == "answer":
            ctx.messages.append({"role": "assistant", "content": plan.answer})
            return await self._finish(ctx, "completed", plan.answer)
        if plan.mode == "explore":
            await self._publish_plan(ctx, "explore", plan, "Working step by step.")
            if plan.understanding:
                ctx.messages.append(
                    {"role": "user", "content": f"Planner notes: {plan.understanding}"}
                )
            return await self._plan(ctx)
        await self._publish_plan(ctx, "plan", plan)

        if any(tiers.get(st.tool, 2) >= RiskTier.SENSITIVE for st in plan.steps):
            reviewed = await self._critique(ctx, plan, catalog, known)
            if reviewed is None:
                return await self._finish(
                    ctx, "failed", "", "the safety review rejected the plan; nothing risky was run"
                )
            plan = reviewed

        repairs = 0
        index = 0
        while index < len(plan.steps):
            self.state.check_halt()
            if ctx.step > self.max_steps:
                return await self._finish(ctx, "failed", "", f"step limit {self.max_steps} reached")
            step = plan.steps[index]
            failure, result = await self._run_step(ctx, step, schemas)
            if failure is None:
                index += 1
                continue
            if result is not None and R.is_user_stop(result):
                if result.error == "halted":
                    self.state.check_halt()
                break
            if repairs >= MAX_REPAIRS:
                return await self._finish(
                    ctx,
                    "failed",
                    "",
                    f"stopped after {MAX_REPAIRS} failed fixes: step {step.tool} - {failure}",
                )
            repairs += 1
            repaired = await self._replan(ctx, plan, step, failure, catalog, known, repairs)
            if repaired.mode != "plan":
                text = repaired.answer or f"I could not finish: {failure}."
                ctx.messages.append({"role": "assistant", "content": text})
                return await self._finish(ctx, "failed", text, failure)
            plan = R.Plan(
                mode="plan",
                understanding=plan.understanding,
                steps=plan.steps[:index] + repaired.steps,
            )
            await self._publish_plan(ctx, "repair", repaired, failure)

        text = await self._answer(ctx)
        ctx.messages.append({"role": "assistant", "content": text})
        if self.learn_skills and ctx.learnable and all(r.ok for r in ctx.records):
            await self._learn(ctx)
        return await self._finish(ctx, "completed", text)

    async def _make_plan(self, ctx: _Ctx, catalog: str, known: set[str]) -> R.Plan:
        messages = [
            {"role": "system", "content": self._fill(R.PLANNER_SYSTEM, catalog)},
            {"role": "user", "content": ctx.goal},
        ]
        result = await self._ask(
            ctx,
            self.role,
            messages,
            tools=[R.SUBMIT_PLAN],
            tool_choice=R.forced(R.SUBMIT_PLAN),
        )
        return R.parse_plan(result, known)

    async def _critique(
        self, ctx: _Ctx, plan: R.Plan, catalog: str, known: set[str]
    ) -> R.Plan | None:
        messages = [
            {"role": "system", "content": self._fill(R.CRITIC_SYSTEM, catalog)},
            {
                "role": "user",
                "content": f"User request: {ctx.goal}\n\nPlan:\n{R.plan_text(plan.steps)}",
            },
        ]
        try:
            review = R.parse_review(
                await self._ask(
                    ctx,
                    self._role("critic", self.role),
                    messages,
                    tools=[R.SUBMIT_REVIEW],
                    tool_choice=R.forced(R.SUBMIT_REVIEW),
                ),
                known,
            )
        except R.PlanParseError as exc:
            logger.info("critic output unusable (%s); keeping the plan", exc)
            return plan
        if review.approve:
            return plan
        if not review.revised:
            return None
        revised = R.Plan(mode="plan", understanding=plan.understanding, steps=review.revised)
        await self._publish_plan(ctx, "critic", revised, "; ".join(review.problems))
        return revised

    async def _replan(
        self,
        ctx: _Ctx,
        plan: R.Plan,
        failed: R.PlanStep,
        failure: str,
        catalog: str,
        known: set[str],
        attempt: int,
    ) -> R.Plan:
        history = "\n".join(r.line() for r in ctx.records) or "(nothing has run yet)"
        messages = [
            {"role": "system", "content": self._fill(R.REPAIR_SYSTEM, catalog)},
            {
                "role": "user",
                "content": (
                    f"Goal: {ctx.goal}\n\nOriginal plan:\n{R.plan_text(plan.steps)}\n\n"
                    f"What happened:\n{history}\n\nThe step {failed.describe()} failed: "
                    f"{failure}. Expected: {failed.expect or 'success'}."
                ),
            },
        ]
        role = self.role if attempt == 1 else self._role("critic", self.role)
        try:
            return R.parse_plan(
                await self._ask(
                    ctx, role, messages, tools=[R.SUBMIT_PLAN], tool_choice=R.forced(R.SUBMIT_PLAN)
                ),
                known,
            )
        except R.PlanParseError as exc:
            return R.Plan(mode="answer", answer=f"I could not fix the plan ({exc}).")

    async def _run_step(
        self, ctx: _Ctx, step: R.PlanStep, schemas: dict[str, dict[str, Any]]
    ) -> tuple[str | None, ToolResult | None]:
        arguments = step.args
        if arguments is None:
            arguments = await self._decide_arguments(ctx, step, schemas[step.tool])
            if arguments is None:
                return f"could not decide the inputs for {step.tool}", None
        call_id = new_id()
        ctx.messages.append(_assistant_calls(step.instruction, [(call_id, step.tool, arguments)]))
        images: list[dict[str, Any]] = []
        result = await self._execute(ctx, call_id, step.tool, arguments, images)
        ctx.messages.extend(images)
        failure = R.check_step(step, result)
        ctx.records.append(
            R.StepRecord(
                number=len(ctx.records) + 1,
                tool=step.tool,
                arguments=arguments,
                ok=failure is None,
                summary=R.summarize_output(result)
                if failure is None
                else f"{failure} ({R.summarize_output(result)})",
            )
        )
        return failure, result

    async def _decide_arguments(
        self, ctx: _Ctx, step: R.PlanStep, schema: dict[str, Any]
    ) -> dict[str, Any] | None:
        history = "\n".join(r.line() for r in ctx.records) or "(no earlier steps)"
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (f"Goal: {ctx.goal}\nEarlier steps:\n{history}\n\nNow: {step.instruction}"),
            }
        ]
        screenshot = next(
            (m for m in reversed(ctx.messages) if isinstance(m.get("content"), list)), None
        )
        role = self._role("router", self.role)
        if screenshot is not None:
            content.extend(c for c in screenshot["content"] if c.get("type") == "image_url")
            role = self.role
        messages = [
            {"role": "system", "content": self._fill(R.STEP_SYSTEM, "")},
            {"role": "user", "content": content},
        ]
        result = await self._ask(ctx, role, messages, tools=[schema], tool_choice=R.forced(schema))
        for call in result.tool_calls or []:
            if call.get("name") == step.tool:
                arguments, error = _parse_arguments(call.get("arguments"))
                return None if error else arguments
        return None

    async def _answer(self, ctx: _Ctx) -> str:
        if not ctx.records:
            return "Nothing needed to be done."
        evidence = "\n".join(r.line() for r in ctx.records)
        messages = [
            {"role": "system", "content": R.ANSWER_SYSTEM},
            {"role": "user", "content": f"User request: {ctx.goal}\n\nStep results:\n{evidence}"},
        ]
        role = self._role("router", self.role)
        text = ((await self._ask(ctx, role, messages)).text or "").strip()
        bad = R.invalid_citations(text, ctx.records)
        if bad:
            messages += [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": f"{', '.join(bad)} do not exist. Only cite the step results listed.",
                },
            ]
            text = ((await self._ask(ctx, role, messages)).text or "").strip() or text
        return R.render_citations(text, ctx.records) or "Done."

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
