"""Prompts, output formats and checks for the plan → execute → verify reasoning pipeline."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

PlanMode = Literal["answer", "plan", "explore"]
MAX_OUTPUT_CHARS = 600
MAX_STEPS = 25

PLANNER_SYSTEM = """You are the planner of OmniDesk, an agent that operates the user's Windows PC.
Workspace folder (file and shell tools only work inside it): {workspace}
Execution mode: {mode}.

Think the task through once, then call submit_plan exactly once. Choose a mode:
- "answer": no tool is needed (greetings, questions you can answer, chit-chat). Put the
  reply in "answer".
- "plan": the task needs tools and you can list the steps now. Put them in "steps".
- "explore": the next steps depend on things you cannot know yet (an unfamiliar website or app,
  searching for something unknown). The agent will then work one step at a time.

For each step give:
- "tool": one tool name from the list below, exactly as written.
- "args_json": the tool's arguments as a JSON object string, e.g. "{{\\"path\\": \\"notes.md\\"}}".
  Use "" if the arguments depend on the result of an earlier step.
- "instruction": what the step does, in one short sentence (used to fill in arguments when
  args_json is "").
- "expect": the result that proves the step worked, in a few words.
- "expect_contains": text that must appear in the tool's output for the step to count as done,
  or "" if no exact text is certain.

Before submitting, check your own draft: is every step necessary, in the right order, using a
real tool with valid arguments, and safe? Prefer reading before changing, and never delete or
overwrite anything the user did not ask you to. Keep plans short.

Available tools (name [risk: 0 read-only, 1 changes things, 2 dangerous]: description; args):
{catalog}"""

CRITIC_SYSTEM = """You review plans of OmniDesk, an agent that operates the user's Windows PC,
before it runs steps that can delete data or run commands. Check that each risky step is really
needed for the user's request, targets the right thing, and cannot destroy data the user did not
mention. Call submit_review exactly once. If the plan is fine, approve it. If not, set approve to
false, list the problems, and give a corrected full plan in revised_steps_json (a JSON array of
steps with the same fields as the original), or "" if the task should not be done at all.

Available tools:
{catalog}"""

REPAIR_SYSTEM = """You repair plans of OmniDesk, an agent that operates the user's Windows PC.
A step did not give the expected result. Using what has happened so far, call submit_plan once
with the remaining steps that will still achieve the goal (mode "plan"), or mode "answer" with a
short explanation for the user if the goal cannot be reached. Do not repeat steps that already
worked. Workspace folder: {workspace}

Available tools (name [risk]: description; arguments):
{catalog}"""

STEP_SYSTEM = """You fill in the arguments for one step of a plan that OmniDesk, an agent on the
user's Windows PC, is running. Call the given tool exactly once with the right arguments, using
the results of the earlier steps. Workspace folder: {workspace}"""

ANSWER_SYSTEM = """You write the final reply of OmniDesk, an agent that just worked on the user's
Windows PC. Reply in a few short sentences in plain language: what was done and the result. Only
state things that the step results below show, and cite the step you rely on as [S1], [S2], ...
right after the claim. If something failed or was skipped, say so honestly."""

_STEP_PROPS = {
    "tool": {"type": "string"},
    "args_json": {"type": "string"},
    "instruction": {"type": "string"},
    "expect": {"type": "string"},
    "expect_contains": {"type": "string"},
}

SUBMIT_PLAN = {
    "type": "function",
    "function": {
        "name": "submit_plan",
        "description": "Submit the plan, or a direct answer, for the user's request.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["answer", "plan", "explore"]},
                "understanding": {"type": "string"},
                "answer": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": _STEP_PROPS,
                        "required": ["tool", "args_json", "instruction", "expect"],
                    },
                },
            },
            "required": ["mode", "understanding"],
        },
    },
}

SUBMIT_REVIEW = {
    "type": "function",
    "function": {
        "name": "submit_review",
        "description": "Approve the plan, or reject it with problems and a corrected plan.",
        "parameters": {
            "type": "object",
            "properties": {
                "approve": {"type": "boolean"},
                "problems": {"type": "array", "items": {"type": "string"}},
                "revised_steps_json": {"type": "string"},
            },
            "required": ["approve"],
        },
    },
}


def forced(tool: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": tool["function"]["name"]}}


@dataclass
class PlanStep:
    tool: str
    args: dict[str, Any] | None
    instruction: str
    expect: str = ""
    expect_contains: str = ""

    @property
    def dynamic(self) -> bool:
        return self.args is None

    def describe(self) -> str:
        args = "(decided when it runs)" if self.args is None else _short(json.dumps(self.args), 160)
        return f"{self.tool} {args} — {self.instruction}"

    def as_json(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "args_json": "" if self.args is None else json.dumps(self.args),
            "instruction": self.instruction,
            "expect": self.expect,
            "expect_contains": self.expect_contains,
        }


@dataclass
class Plan:
    mode: PlanMode
    understanding: str = ""
    answer: str = ""
    steps: list[PlanStep] = field(default_factory=list)


@dataclass
class Review:
    approve: bool
    problems: list[str]
    revised: list[PlanStep] | None


@dataclass
class StepRecord:
    number: int
    tool: str
    arguments: dict[str, Any]
    ok: bool
    summary: str

    @property
    def label(self) -> str:
        return f"S{self.number}"

    def line(self) -> str:
        status = "ok" if self.ok else "FAILED"
        args = _short(json.dumps(self.arguments), 200)
        return f"[{self.label}] {self.tool} {args} → {status}: {self.summary}"


class PlanParseError(ValueError):
    pass


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def catalog_text(tools: list[Any]) -> str:
    lines = []
    for t in sorted(tools, key=lambda t: t.name):
        props = (t.input_schema or {}).get("properties", {}) or {}
        required = set((t.input_schema or {}).get("required", []) or [])
        args = ", ".join(f"{name}{'' if name in required else '?'}" for name in props)
        description = _short((t.description or "").split("\n")[0], 140)
        lines.append(f"- {t.name} [{int(t.risk_tier)}]: {description}; ({args})")
    return "\n".join(lines)


def _tool_arguments(result: Any, name: str) -> dict[str, Any] | None:
    for call in getattr(result, "tool_calls", None) or []:
        if call.get("name") != name:
            continue
        raw = call.get("arguments") or "{}"
        try:
            value = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            raise PlanParseError(f"{name} arguments are not valid JSON") from None
        if isinstance(value, dict):
            return value
    text = getattr(result, "text", "") or ""
    found = re.search(r"\{.*\}", text, re.S)
    if found:
        try:
            value = json.loads(found.group(0))
        except json.JSONDecodeError:
            return None
        if isinstance(value, dict) and ("mode" in value or "approve" in value):
            return value
    return None


def _parse_args(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        raise PlanParseError(f"step arguments are not valid JSON: {_short(text, 80)}") from None
    if not isinstance(value, dict):
        raise PlanParseError("step arguments must be a JSON object")
    return value


def parse_steps(items: Any, known_tools: set[str]) -> list[PlanStep]:
    if isinstance(items, str):
        try:
            items = json.loads(items) if items.strip() else []
        except json.JSONDecodeError:
            raise PlanParseError("steps are not valid JSON") from None
    if not isinstance(items, list):
        raise PlanParseError("steps must be a list")
    steps = []
    for item in items[:MAX_STEPS]:
        if not isinstance(item, dict):
            raise PlanParseError("each step must be an object")
        tool = str(item.get("tool", "")).strip()
        if tool not in known_tools:
            raise PlanParseError(f"unknown tool {tool!r}")
        instruction = str(item.get("instruction", "")).strip()
        args = _parse_args(item.get("args_json", item.get("args")))
        if args is None and not instruction:
            raise PlanParseError(f"step {tool} has neither arguments nor an instruction")
        steps.append(
            PlanStep(
                tool=tool,
                args=args,
                instruction=instruction or tool,
                expect=str(item.get("expect", "")).strip(),
                expect_contains=str(item.get("expect_contains", "") or "").strip(),
            )
        )
    return steps


def parse_plan(result: Any, known_tools: set[str]) -> Plan:
    data = _tool_arguments(result, "submit_plan")
    if data is None:
        text = (getattr(result, "text", "") or "").strip()
        if text and not getattr(result, "tool_calls", None):
            return Plan(mode="answer", answer=text)
        raise PlanParseError("the model did not submit a plan")
    mode = data.get("mode")
    if mode not in ("answer", "plan", "explore"):
        raise PlanParseError(f"unknown plan mode {mode!r}")
    plan = Plan(mode=mode, understanding=str(data.get("understanding", "")).strip())
    if mode == "answer":
        plan.answer = str(data.get("answer", "")).strip()
        if not plan.answer:
            raise PlanParseError("answer mode without an answer")
    elif mode == "plan":
        plan.steps = parse_steps(data.get("steps", []), known_tools)
        if not plan.steps:
            raise PlanParseError("plan mode without steps")
    return plan


def parse_review(result: Any, known_tools: set[str]) -> Review:
    data = _tool_arguments(result, "submit_review")
    if data is None:
        raise PlanParseError("the critic did not submit a review")
    approve = bool(data.get("approve"))
    problems = [str(p) for p in data.get("problems", []) or [] if str(p).strip()]
    revised = None
    raw = data.get("revised_steps_json", "")
    if not approve and raw and str(raw).strip():
        revised = parse_steps(raw, known_tools)
    return Review(approve=approve, problems=problems, revised=revised)


def summarize_output(result: Any) -> str:
    if not result.ok:
        return _short(f"error: {result.error}", MAX_OUTPUT_CHARS)
    output = result.output
    if isinstance(output, dict) and "png_base64" in output:
        output = {k: v for k, v in output.items() if k != "png_base64"} | {"screenshot": "attached"}
    text = (
        output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
    )
    return _short(text, MAX_OUTPUT_CHARS)


def check_step(step: PlanStep, result: Any) -> str | None:
    if not result.ok:
        return result.error or "the tool failed"
    output = result.output
    if isinstance(output, dict):
        if output.get("loop_detected"):
            return "the same action keeps repeating"
        if output.get("state_changed") is False:
            return "the action had no visible effect"
        if output.get("verified") is False:
            return "the result could not be verified"
    if step.expect_contains:
        haystack = (
            output
            if isinstance(output, str)
            else json.dumps(output, ensure_ascii=False, default=str)
        )
        if step.expect_contains.lower() not in haystack.lower():
            return f"expected to see {step.expect_contains!r} in the result"
    return None


def is_user_stop(result: Any) -> bool:
    error = (result.error or "").lower()
    return not result.ok and (
        "denied" in error or "timed out" in error or "halted" in error or "permission" in error
    )


_CITATION = re.compile(r"\[S(\d+)\]")


def invalid_citations(text: str, records: list[StepRecord]) -> list[str]:
    known = {r.number for r in records}
    return sorted({f"S{n}" for n in map(int, _CITATION.findall(text)) if n not in known})


def render_citations(text: str, records: list[StepRecord]) -> str:
    known = {r.number for r in records}

    def swap(match: re.Match[str]) -> str:
        number = int(match.group(1))
        return f"(step {number})" if number in known else ""

    cleaned = _CITATION.sub(swap, text)
    return re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", cleaned)).strip()


def plan_text(steps: list[PlanStep]) -> str:
    return "\n".join(
        f"{i}. {s.describe()} (expect: {s.expect or 'success'})" for i, s in enumerate(steps, 1)
    )
