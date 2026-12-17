import asyncio
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from backend.core.schemas import AgentEvent, EventType, ExecutionMode
from backend.l3_reasoning import reasoning as R
from tests.orchestrator_fakes import agent_stack


def tool_reply(name: str, **arguments: Any) -> SimpleNamespace:
    return SimpleNamespace(
        text="", tool_calls=[{"id": "x", "name": name, "arguments": json.dumps(arguments)}]
    )


def text_reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(text=text, tool_calls=[])


def step(tool: str, args: dict[str, Any] | None, instruction: str, **extra: str) -> dict[str, Any]:
    return {
        "tool": tool,
        "args_json": "" if args is None else json.dumps(args),
        "instruction": instruction,
        "expect": extra.get("expect", "works"),
        "expect_contains": extra.get("expect_contains", ""),
    }


def plan(*steps: dict[str, Any], understanding: str = "user wants files") -> SimpleNamespace:
    return tool_reply("submit_plan", mode="plan", understanding=understanding, steps=list(steps))


Handler = Callable[[str, str, list[dict[str, Any]], list[dict[str, Any]]], Any]


class Brain:
    """A fake model gateway: one scripted reply per kind of call, in order."""

    def __init__(self, roles: set[str] | None = None, **scripts: list[Any]) -> None:
        self.roles = roles if roles is not None else {"planner", "router", "critic"}
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.calls: list[tuple[str, str]] = []
        self.prompts: list[list[dict[str, Any]]] = []

    def has_role(self, role: str) -> bool:
        return role in self.roles

    async def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        *,
        session_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not tools:
            kind = "answer"
        elif len(tools) == 1:
            kind = tools[0]["function"]["name"]
            if kind not in ("submit_plan", "submit_review"):
                kind = "fill"
            elif kind == "submit_plan" and "repair" in messages[0]["content"][:80]:
                kind = "repair"
        else:
            kind = "step"
        self.calls.append((role, kind))
        self.prompts.append(messages)
        script = self.scripts.get(kind, [])
        assert script, f"unexpected {kind} call from role {role}"
        reply = script.pop(0)
        return reply(messages) if callable(reply) else reply


async def run(tmp_path, brain: Brain, goal: str, **kw: Any):
    async with agent_stack(tmp_path, brain, strategy="pipeline", **kw) as s:
        seen: list[AgentEvent] = []
        s.bus.subscribe(seen.append, name="spy")
        result = await s.orchestrator.run(goal)
        await s.bus.wait_idle()
        files = {
            p.name: p.read_text()
            for p in s.ws.rglob("*")
            if p.is_file() and ".omnidesk" not in str(p)
        }
        skills = await s.skills.all()
        return result, seen, files, skills


async def test_simple_question_is_answered_in_one_call(tmp_path) -> None:
    brain = Brain(
        submit_plan=[
            tool_reply(
                "submit_plan", mode="answer", understanding="greeting", answer="Hi! How can I help?"
            )
        ]
    )
    result, seen, files, _ = await run(tmp_path, brain, "hi")
    assert result.status == "completed"
    assert result.text == "Hi! How can I help?"
    assert brain.calls == [("planner", "submit_plan")]
    assert result.planner_calls == 1
    assert files == {}
    assert not any(e.type is EventType.TOOL_CALL_REQUESTED for e in seen)


async def test_plan_runs_without_model_calls_between_steps(tmp_path) -> None:
    brain = Brain(
        submit_plan=[
            plan(
                step(
                    "files_write",
                    {"path": "notes/today.md", "content": "milk\neggs"},
                    "Write the list",
                ),
                step(
                    "files_read", {"path": "notes/today.md"}, "Read it back", expect_contains="eggs"
                ),
            )
        ],
        answer=[text_reply("Created notes/today.md with your list [S1] and checked it [S2].")],
    )
    result, seen, files, skills = await run(
        tmp_path, brain, "make a shopping list in notes/today.md"
    )
    assert result.status == "completed"
    assert brain.calls == [("planner", "submit_plan"), ("router", "answer")]
    assert result.text == "Created notes/today.md with your list (step 1) and checked it (step 2)."
    assert files == {"today.md": "milk\neggs"}
    assert len(skills) == 1
    plans = [e.payload for e in seen if e.type is EventType.PLAN_UPDATED]
    assert [p["stage"] for p in plans] == ["plan"]
    assert [s["tool"] for s in plans[0]["steps"]] == ["files_write", "files_read"]
    answer_prompt = brain.prompts[-1][1]["content"]
    assert "[S1] files_write" in answer_prompt and "[S2] files_read" in answer_prompt


async def test_dynamic_step_asks_the_small_model_for_arguments(tmp_path) -> None:
    def fill(messages: list[dict[str, Any]]) -> Any:
        text = messages[1]["content"][0]["text"]
        assert "[S1] files_list" in text and "report.txt" in text
        return tool_reply("files_read", path="report.txt")

    async with agent_stack(tmp_path, None) as s:
        (s.ws / "report.txt").write_text("quarterly numbers")
    brain = Brain(
        submit_plan=[
            plan(
                step("files_list", {"path": "."}, "List the workspace"),
                step(
                    "files_read",
                    None,
                    "Read the report file found above",
                    expect_contains="quarterly",
                ),
            )
        ],
        fill=[fill],
        answer=[text_reply("The report says quarterly numbers [S2].")],
    )
    result, *_ = await run(tmp_path, brain, "what does my report say?")
    assert result.status == "completed", result.error
    assert brain.calls == [("planner", "submit_plan"), ("router", "fill"), ("router", "answer")]
    assert result.text == "The report says quarterly numbers (step 2)."


async def test_mismatch_triggers_one_repair_that_patches_the_rest(tmp_path) -> None:
    def repair(messages: list[dict[str, Any]]) -> Any:
        body = messages[1]["content"]
        assert "expected to see 'banana'" in body
        assert "[S1] files_write" in body and "[S2] files_read" in body
        return plan(
            step("files_append", {"path": "fruit.txt", "content": "\nbanana"}, "Add banana"),
            step("files_read", {"path": "fruit.txt"}, "Check", expect_contains="banana"),
        )

    brain = Brain(
        submit_plan=[
            plan(
                step("files_write", {"path": "fruit.txt", "content": "apple"}, "Write fruits"),
                step("files_read", {"path": "fruit.txt"}, "Check", expect_contains="banana"),
            )
        ],
        repair=[repair],
        answer=[text_reply("fruit.txt now has apple and banana [S4].")],
    )
    result, seen, files, skills = await run(tmp_path, brain, "fruit.txt with apple and banana")
    assert result.status == "completed"
    assert files == {"fruit.txt": "apple\nbanana"}
    assert brain.calls == [
        ("planner", "submit_plan"),
        ("planner", "repair"),
        ("router", "answer"),
    ]
    assert [e.payload["stage"] for e in seen if e.type is EventType.PLAN_UPDATED] == [
        "plan",
        "repair",
    ]
    assert skills == []


async def test_gives_up_after_two_failed_repairs_using_a_stronger_model(tmp_path) -> None:
    bad = step("files_read", {"path": "missing.txt"}, "Read the missing file")
    brain = Brain(submit_plan=[plan(bad)], repair=[plan(bad), plan(bad)])
    result, *_ = await run(tmp_path, brain, "read missing.txt")
    assert result.status == "failed"
    assert result.error.startswith("stopped after 2 failed fixes: step files_read")
    assert brain.calls == [("planner", "submit_plan"), ("planner", "repair"), ("critic", "repair")]


async def test_repair_can_give_up_with_an_explanation(tmp_path) -> None:
    brain = Brain(
        submit_plan=[plan(step("files_read", {"path": "nope.txt"}, "Read"))],
        repair=[
            tool_reply(
                "submit_plan",
                mode="answer",
                understanding="",
                answer="There is no nope.txt in your workspace.",
            )
        ],
    )
    result, *_ = await run(tmp_path, brain, "read nope.txt")
    assert result.status == "failed"
    assert result.text == "There is no nope.txt in your workspace."


async def test_critic_reviews_risky_plans_and_can_correct_them(tmp_path) -> None:
    async with agent_stack(tmp_path, None) as s:
        (s.ws / "keep.txt").write_text("important")
        (s.ws / "old.log").write_text("junk")

    def critic(messages: list[dict[str, Any]]) -> Any:
        assert "files_delete" in messages[1]["content"]
        return tool_reply(
            "submit_review",
            approve=False,
            problems=["keep.txt was not asked to be deleted"],
            revised_steps_json=json.dumps(
                [step("files_delete", {"path": "old.log"}, "Delete the log")]
            ),
        )

    brain = Brain(
        submit_plan=[
            plan(
                step("files_delete", {"path": "keep.txt"}, "Delete"),
                step("files_delete", {"path": "old.log"}, "Delete"),
            )
        ],
        submit_review=[critic],
        answer=[text_reply("Deleted old.log [S1].")],
    )
    result, seen, files, _ = await run(tmp_path, brain, "delete the old log")
    assert result.status == "completed"
    assert files == {"keep.txt": "important"}
    assert ("critic", "submit_review") in brain.calls
    stages = [e.payload for e in seen if e.type is EventType.PLAN_UPDATED]
    assert [p["stage"] for p in stages] == ["plan", "critic"]
    assert stages[1]["note"] == "keep.txt was not asked to be deleted"


async def test_critic_rejection_without_a_fix_runs_nothing(tmp_path) -> None:
    async with agent_stack(tmp_path, None) as s:
        (s.ws / "keep.txt").write_text("important")
    brain = Brain(
        submit_plan=[plan(step("files_delete", {"path": "keep.txt"}, "Delete"))],
        submit_review=[
            tool_reply("submit_review", approve=False, problems=["unsafe"], revised_steps_json="")
        ],
    )
    result, _, files, _ = await run(tmp_path, brain, "clean up")
    assert result.status == "failed"
    assert "safety review rejected" in result.error
    assert files == {"keep.txt": "important"}


async def test_safe_plans_skip_the_critic(tmp_path) -> None:
    brain = Brain(
        submit_plan=[plan(step("files_write", {"path": "a.txt", "content": "a"}, "Write"))],
        answer=[text_reply("Wrote a.txt [S1].")],
    )
    await run(tmp_path, brain, "write a.txt")
    assert all(kind != "submit_review" for _, kind in brain.calls)


async def test_invalid_citations_get_one_retry(tmp_path) -> None:
    brain = Brain(
        submit_plan=[plan(step("files_write", {"path": "a.txt", "content": "a"}, "Write"))],
        answer=[
            text_reply("Wrote a.txt [S1] and emailed it [S7]."),
            text_reply("Wrote a.txt [S1]."),
        ],
    )
    result, *_ = await run(tmp_path, brain, "write a.txt")
    assert result.text == "Wrote a.txt (step 1)."
    assert brain.calls[-2:] == [("router", "answer"), ("router", "answer")]
    assert "S7 do not exist" in brain.prompts[-1][-1]["content"]


async def test_explore_and_unusable_plans_fall_back_to_step_by_step(tmp_path) -> None:
    step_reply = text_reply("Looked around; nothing to do.")
    brain = Brain(
        submit_plan=[tool_reply("submit_plan", mode="explore", understanding="need to look first")],
        step=[step_reply],
    )
    result, seen, *_ = await run(tmp_path, brain, "find something on a website")
    assert result.status == "completed" and result.text == "Looked around; nothing to do."
    assert [c[1] for c in brain.calls] == ["submit_plan", "step"]
    assert any(e.type is EventType.PLAN_UPDATED and e.payload["stage"] == "explore" for e in seen)

    brain = Brain(
        submit_plan=[plan(step("teleport", {}, "Beam me up"))],
        step=[text_reply("Done the slow way.")],
    )
    result, *_ = await run(tmp_path / "b", brain, "do it")
    assert result.text == "Done the slow way."


async def test_denied_step_stops_without_repairs(tmp_path) -> None:
    brain = Brain(
        submit_plan=[
            plan(
                step("files_write", {"path": "a.txt", "content": "a"}, "Write"),
                step("files_write", {"path": "b.txt", "content": "b"}, "Write"),
            )
        ],
        answer=[text_reply("I did not write a.txt because you declined [S1].")],
    )
    async with agent_stack(tmp_path, brain, strategy="pipeline", mode=ExecutionMode.MANUAL) as s:

        async def deny(event: AgentEvent) -> None:
            s.gate.resolve(event.correlation_id, False, by="test")

        s.bus.subscribe(deny, EventType.PERMISSION_REQUESTED, name="deny")
        result = await s.orchestrator.run("write two files")
        assert not (s.ws / "a.txt").exists() and not (s.ws / "b.txt").exists()
    assert result.status == "completed"
    assert result.text == "I did not write a.txt because you declined (step 1)."
    assert all(kind != "repair" for _, kind in brain.calls)


async def test_halt_during_pipeline_stops_cleanly(tmp_path) -> None:
    class SlowBrain(Brain):
        async def complete(self, role: str, messages: Any, **kw: Any) -> Any:
            await asyncio.sleep(3600)

    async with agent_stack(tmp_path, SlowBrain(), strategy="pipeline") as s:
        task = s.state.track(s.orchestrator.run("long"), name="run")
        await asyncio.sleep(0.05)
        s.state.halt("test", triggered_by="test")
        with pytest.raises(asyncio.CancelledError):
            await task
        runs = await s.sessions.list_runs()
        assert runs[0].status == "halted"


def test_plan_parsing_rules() -> None:
    known = {"files_read", "files_write"}
    good = plan(
        step("files_read", {"path": "a"}, "Read"), step("files_write", None, "Write what was read")
    )
    parsed = R.parse_plan(good, known)
    assert (
        parsed.mode == "plan" and parsed.steps[1].dynamic and parsed.steps[0].args == {"path": "a"}
    )
    assert R.parse_plan(text_reply("Just chatting"), known).answer == "Just chatting"
    for bad in (
        plan(step("files_delete", {}, "x")),
        plan(),
        tool_reply("submit_plan", mode="answer", understanding=""),
        tool_reply("submit_plan", mode="dance", understanding=""),
        tool_reply("files_read", path="a"),
        SimpleNamespace(text="", tool_calls=[{"name": "submit_plan", "arguments": "{oops"}]),
        plan({"tool": "files_read", "args_json": "[1]", "instruction": "x", "expect": ""}),
        plan({"tool": "files_read", "args_json": "", "instruction": "", "expect": ""}),
    ):
        with pytest.raises(R.PlanParseError):
            R.parse_plan(bad, known)
    fenced = text_reply(
        'Here: ```json\n{"mode": "answer", "understanding": "", "answer": "ok"}\n```'
    )
    assert R.parse_plan(fenced, known).answer == "ok"


def test_step_checks_and_citations() -> None:
    ok = SimpleNamespace(ok=True, output={"text": "Hello World"}, error=None)
    st = R.PlanStep("files_read", {}, "Read", expect_contains="world")
    assert R.check_step(st, ok) is None
    assert "expected to see 'moon'" in R.check_step(
        R.PlanStep("files_read", {}, "r", expect_contains="moon"), ok
    )
    for output, reason in (
        ({"state_changed": False}, "no visible effect"),
        ({"loop_detected": True}, "keeps repeating"),
        ({"verified": False}, "could not be verified"),
    ):
        assert reason in R.check_step(
            R.PlanStep("t", {}, "x"), SimpleNamespace(ok=True, output=output, error=None)
        )
    assert R.check_step(st, SimpleNamespace(ok=False, output=None, error="boom")) == "boom"
    assert R.is_user_stop(SimpleNamespace(ok=False, error="permission denied by ui"))
    assert not R.is_user_stop(SimpleNamespace(ok=False, error="file not found"))

    records = [R.StepRecord(1, "files_write", {}, True, "ok")]
    assert R.invalid_citations("did it [S1] and [S3]", records) == ["S3"]
    assert R.render_citations("Did it [S1] and that [S3].", records) == "Did it (step 1) and that."
    shot = SimpleNamespace(ok=True, output={"png_base64": "x" * 9000, "width": 10}, error=None)
    assert "x" * 50 not in R.summarize_output(shot)


def test_catalog_lists_tools_compactly() -> None:
    tool = SimpleNamespace(
        name="files_write",
        description="Write a file.\nMore detail.",
        input_schema={
            "properties": {"path": {}, "content": {}, "overwrite": {}},
            "required": ["path", "content"],
        },
        risk_tier=1,
    )
    assert R.catalog_text([tool]) == "- files_write [1]: Write a file.; (path, content, overwrite?)"
    prompt = R.PLANNER_SYSTEM.format(workspace="W", mode="auto", catalog="C")
    assert '"{\\"path\\": \\"notes.md\\"}"' in prompt


async def test_pipeline_through_the_real_gateway(tmp_path) -> None:
    from backend.core.settings import Settings
    from backend.l3_reasoning.key_vault import KeyVault
    from backend.runtime import open_runtime
    from tests.llm_fakes import FakeProvider, MemoryKeyring, chunk, tool_delta

    routes = tmp_path / "models.toml"
    routes.write_text(
        """
[[roles.planner]]
name = "local-test"
model = "ollama_chat/test"
provider = "ollama"
"""
    )
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path / "ws",
        data_dir=tmp_path / "data",
        embedder="hash",
        models_config=routes,
        default_mode=ExecutionMode.AUTONOMOUS,
    )
    assert settings.reasoning == "pipeline"
    args = json.dumps(
        {
            "mode": "plan",
            "understanding": "write a note",
            "steps": [step("files_write", {"path": "n.txt", "content": "hi"}, "Write the note")],
        }
    )
    provider = FakeProvider()
    provider.script(
        "ollama_chat/test",
        [
            chunk(reasoning="Simple: one write."),
            chunk(tool_calls=[tool_delta(0, id="p1", name="submit_plan", args=args)]),
            chunk(usage=(300, 40)),
        ],
        [chunk(content="Wrote n.txt [S1]."), chunk(usage=(90, 8))],
    )
    vault = KeyVault(backend=MemoryKeyring(), env={})
    async with open_runtime(
        settings, hotkey=False, desktop=False, vault=vault, completion_fn=provider
    ) as rt:
        result = await rt.orchestrator.run("write hi to n.txt")
        totals = await rt.tracker.totals(session_id=rt.state.session_id)
    assert result.status == "completed", result.error
    assert result.text == "Wrote n.txt (step 1)."
    assert result.planner_calls == 2
    assert totals.calls == 2 and totals.total_tokens == 438
    assert (tmp_path / "ws" / "n.txt").read_text() == "hi"
    first = provider.calls[0]
    assert first["tool_choice"] == {"type": "function", "function": {"name": "submit_plan"}}
    assert [t["function"]["name"] for t in first["tools"]] == ["submit_plan"]
    assert "files_write [1]" in first["messages"][0]["content"]
