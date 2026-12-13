import json

import pytest
from fastmcp import FastMCP

from backend.core.orchestrator import INTERRUPTED_NOTE, NOT_RUN_NOTE
from backend.core.schemas import AgentEvent, EventType, ExecutionMode, ThoughtSteered
from backend.l3_reasoning.gateway import AllRoutesFailedError
from tests.orchestrator_fakes import (
    ScriptedPlanner,
    SimulatedCrash,
    agent_stack,
    call,
    calls,
    final,
)


def log_step(n: int):
    return call("files_append", path="log.txt", content=f"{n}\n")


def tool_messages(messages):
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


async def test_plans_executes_and_completes(tmp_path):
    planner = ScriptedPlanner(log_step(1), log_step(2), final("Logged two lines."))
    async with agent_stack(tmp_path, planner) as a:
        result = await a.orchestrator.run("log two lines")
        assert (result.status, result.text, result.steps) == ("completed", "Logged two lines.", 2)
        assert result.planner_calls == 3 and result.plan_source == "planner"
        assert (a.ws / "log.txt").read_text() == "1\n2\n"
        cps = await a.sessions.checkpoints(result.run_id)
        assert [(c.step, c.status, c.tool_name) for c in cps] == [
            (1, "done", "files_append"),
            (2, "done", "files_append"),
        ]
        run = await a.sessions.get_run(result.run_id)
        assert run.status == "completed" and run.last_step == 2
        second_prompt = planner.calls[1]
        assert second_prompt[0]["role"] == "system" and "OmniDesk" in second_prompt[0]["content"]
        assert second_prompt[2]["tool_calls"][0]["function"]["name"] == "files_append"
        assert tool_messages(second_prompt)[0]["ok"] is True
        assert any(t["function"]["name"] == "files_write" for t in planner.tools[0])


async def test_crash_between_steps_resumes_at_step_n_plus_1(tmp_path):
    crashing = ScriptedPlanner(log_step(1), log_step(2), SimulatedCrash())
    with pytest.raises(SimulatedCrash):
        async with agent_stack(tmp_path, crashing) as a:
            await a.orchestrator.run("append three numbered lines to log.txt")
    async with agent_stack(tmp_path, ScriptedPlanner()) as a:
        [run] = await a.sessions.interrupted_runs()
        assert run.status == "running" and run.last_step == 2
        run_id = run.id
        assert (a.ws / "log.txt").read_text() == "1\n2\n"

    executed: list[AgentEvent] = []
    resumed = ScriptedPlanner(log_step(3), final("All three lines written."))
    async with agent_stack(tmp_path, resumed) as a:
        a.bus.subscribe(executed.append, EventType.CHECKPOINT_SAVED)
        result = await a.orchestrator.resume(run_id)
        await a.bus.wait_idle()
        assert result.status == "completed" and result.steps == 3
        assert [e.payload["step"] for e in executed] == [3]
        assert (a.ws / "log.txt").read_text() == "1\n2\n3\n"
        first_prompt = resumed.calls[0]
        assert [t["output"]["bytes_appended"] for t in tool_messages(first_prompt)] == [2, 2]
        assert first_prompt[1]["content"] == "append three numbered lines to log.txt"
        cps = await a.sessions.checkpoints(run_id)
        assert [(c.step, c.status) for c in cps] == [(1, "done"), (2, "done"), (3, "done")]
        with pytest.raises(ValueError, match="not resumable"):
            await a.orchestrator.resume(run_id)


async def test_crash_inside_a_tool_marks_it_interrupted(tmp_path, monkeypatch):
    planner = ScriptedPlanner(log_step(1), log_step(2), log_step(3))
    with pytest.raises(SimulatedCrash):
        async with agent_stack(tmp_path, planner) as a:
            real_call = a.manager.call

            async def crash_on_third(call_obj, *args, **kwargs):
                if call_obj.arguments.get("content") == "3\n":
                    raise SimulatedCrash
                return await real_call(call_obj, *args, **kwargs)

            monkeypatch.setattr(a.manager, "call", crash_on_third)
            await a.orchestrator.run("write lines")

    resumed = ScriptedPlanner(log_step(3), final("done"))
    async with agent_stack(tmp_path, resumed) as a:
        [run] = await a.sessions.interrupted_runs()
        result = await a.orchestrator.resume(run.id)
        assert result.status == "completed"
        prompt = resumed.calls[0]
        notes = tool_messages(prompt)
        assert notes[-1] == {"ok": False, "error": INTERRUPTED_NOTE}
        assert prompt[-1]["role"] == "tool"
        cps = await a.sessions.checkpoints(run.id)
        assert [(c.step, c.status) for c in cps] == [
            (1, "done"),
            (2, "done"),
            (3, "interrupted"),
            (4, "done"),
        ]
        assert (a.ws / "log.txt").read_text() == "1\n2\n3\n"


async def test_crash_before_second_parallel_call_repairs_history(tmp_path, monkeypatch):
    planner = ScriptedPlanner(
        calls(
            ("files_append", {"path": "log.txt", "content": "a\n"}),
            ("files_append", {"path": "log.txt", "content": "b\n"}),
        )
    )
    with pytest.raises(SimulatedCrash):
        async with agent_stack(tmp_path, planner) as a:
            real_started = a.sessions.step_started

            async def crash_at_second(run_id, step, call_obj, messages=None):
                if step == 2:
                    raise SimulatedCrash
                return await real_started(run_id, step, call_obj, messages)

            monkeypatch.setattr(a.sessions, "step_started", crash_at_second)
            await a.orchestrator.run("two appends")
    resumed = ScriptedPlanner(final("ok"))
    async with agent_stack(tmp_path, resumed) as a:
        [run] = await a.sessions.interrupted_runs()
        await a.orchestrator.resume(run.id)
        notes = tool_messages(resumed.calls[0])
        assert notes[0]["ok"] is True
        assert notes[1] == {"ok": False, "error": NOT_RUN_NOTE}


async def test_resume_with_no_checkpoints_restarts_from_goal(tmp_path):
    with pytest.raises(SimulatedCrash):
        async with agent_stack(tmp_path, ScriptedPlanner(SimulatedCrash())) as a:
            await a.orchestrator.run("say hi")
    resumed = ScriptedPlanner(final("hi"))
    async with agent_stack(tmp_path, resumed) as a:
        [run] = await a.sessions.interrupted_runs()
        result = await a.orchestrator.resume(run.id)
        assert result.text == "hi"
        assert [m["role"] for m in resumed.calls[0]] == ["system", "user"]


async def test_skill_learned_then_replayed_with_zero_planner_calls(tmp_path):
    learn = ScriptedPlanner(
        call("files_list"),
        call("files_write", path="docs/report.txt", content="hello world"),
        final("Created the file."),
    )
    async with agent_stack(tmp_path, learn) as a:
        first = await a.orchestrator.run("Create a file named report.txt containing hello world")
        assert first.status == "completed" and first.plan_source == "planner"
        [skill] = await a.skills.all()
        assert skill.goal_template == "Create a file named {p0} containing {p1}"
        assert [s["tool"] for s in skill.steps] == ["files_write"]
        assert skill.steps[0]["arguments"]["path"] == "docs/{p0}"

    no_planner = ScriptedPlanner()
    async with agent_stack(tmp_path, no_planner) as a:
        result = await a.orchestrator.run("create a file named todo.md containing buy milk")
        assert result.status == "completed"
        assert result.plan_source == "skill"
        assert result.planner_calls == 0 and no_planner.calls == []
        assert (a.ws / "docs" / "todo.md").read_text() == "buy milk"
        [skill] = await a.skills.all()
        assert skill.uses == 1 and skill.failures == 0
        run = await a.sessions.get_run(result.run_id)
        assert run.plan_source == "skill" and run.skill_id == skill.id

        unrelated = ScriptedPlanner(final("nothing to do"))
        a.orchestrator.gateway = unrelated
        other = await a.orchestrator.run("What time is it?")
        assert other.plan_source == "planner" and len(unrelated.calls) == 1


async def test_failed_replay_falls_back_to_planner(tmp_path):
    learn = ScriptedPlanner(
        call("files_move", src="a.txt", dst="b.txt"),
        final("moved"),
    )
    async with agent_stack(tmp_path, learn) as a:
        (a.ws / "a.txt").write_text("x")
        await a.orchestrator.run("Rename a.txt to b.txt")
        assert len(await a.skills.all()) == 1

    fallback = ScriptedPlanner(final("x.txt does not exist, nothing to rename."))
    async with agent_stack(tmp_path, fallback) as a:
        result = await a.orchestrator.run("Rename x.txt to y.txt")
        assert result.plan_source == "skill+planner"
        assert result.planner_calls == 1
        assert "saved skill was replayed" in fallback.calls[0][-1]["content"]
        [skill] = await a.skills.all()
        assert (skill.uses, skill.failures) == (1, 1)


async def test_permission_denial_is_reported_to_planner(tmp_path):
    planner = ScriptedPlanner(call("files_delete", path="keep.txt"), final("I was not allowed."))
    async with agent_stack(tmp_path, planner, mode=ExecutionMode.AUTO) as a:
        (a.ws / "keep.txt").write_text("keep")
        a.bus.subscribe(
            lambda e: a.gate.resolve(e.correlation_id, False), EventType.PERMISSION_REQUESTED
        )
        result = await a.orchestrator.run("delete keep.txt")
        assert result.status == "completed"
        assert tool_messages(planner.calls[1])[0]["error"] == "permission denied (user)"
        assert (a.ws / "keep.txt").exists()
        assert await a.skills.all() == []


async def test_halt_stops_run_and_is_not_resumable(tmp_path):
    state_holder = {}

    def halt_then_call(messages):
        state_holder["state"].halt("hotkey", triggered_by="test")
        return log_step(2)

    planner = ScriptedPlanner(log_step(1), halt_then_call)
    async with agent_stack(tmp_path, planner) as a:
        state_holder["state"] = a.state
        result = await a.orchestrator.run("log lines")
        assert result.status == "halted"
        assert (a.ws / "log.txt").read_text() == "1\n"
        assert await a.sessions.interrupted_runs() == []
        a.state.reset_halt()
        with pytest.raises(ValueError):
            await a.orchestrator.resume(result.run_id)


async def test_model_failure_step_limit_and_bad_arguments(tmp_path):
    async with agent_stack(tmp_path, ScriptedPlanner(AllRoutesFailedError("planner", []))) as a:
        result = await a.orchestrator.run("anything")
        assert result.status == "failed" and "all routes failed" in result.error

    looping = ScriptedPlanner(*(log_step(i) for i in range(5)))
    async with agent_stack(tmp_path / "b", looping, max_steps=2) as a:
        result = await a.orchestrator.run("never ends")
        assert result.status == "failed" and "step limit" in result.error

    bad = ScriptedPlanner(call("files_write", path="x"), final("gave up"))
    bad.script[0] = {"kind": "call", "calls": [("files_write", "{not json")]}
    async with agent_stack(tmp_path / "c", bad) as a:
        result = await a.orchestrator.run("bad json")
        assert result.status == "completed" and result.steps == 0
        assert "invalid JSON" in tool_messages(bad.calls[1])[0]["error"]
        with pytest.raises(ValueError):
            await a.orchestrator.run("   ")


async def test_screenshots_become_images_and_are_not_checkpointed(tmp_path):
    cam = FastMCP("cam")
    big = "iVBORw0KGgo" + "A" * 400

    @cam.tool(name="snap", meta={"risk_tier": 0})
    def snap() -> dict:
        """Take a picture."""
        return {"png_base64": big, "width": 10, "height": 10}

    planner = ScriptedPlanner(call("cam_snap"), final("seen"))
    async with agent_stack(tmp_path, planner, extra_servers={"cam": cam}) as a:
        result = await a.orchestrator.run("look at the screen")
        prompt = planner.calls[1]
        assert "attached in the next message" in prompt[-2]["content"]
        image = prompt[-1]["content"][1]["image_url"]["url"]
        assert image.endswith(big)
        [cp] = await a.sessions.checkpoints(result.run_id)
        assert big not in json.dumps(cp.messages) and big not in json.dumps(cp.result)


async def test_thought_revisions_recorded_from_bus(tmp_path):
    async with agent_stack(tmp_path, ScriptedPlanner()) as a:
        for cut, note in ((5, "use the file explorer"), (2, "actually, use search")):
            await a.bus.publish(
                AgentEvent(
                    type=EventType.THOUGHT_STEERED,
                    source="l3_reasoning",
                    session_id=None,
                    payload=ThoughtSteered(
                        stream_id="s1",
                        cut_offset=cut,
                        kept_prefix="Hello world"[:cut],
                        steering_text=note,
                        strategy="synthetic_continuation",
                    ),
                )
            )
        await a.bus.wait_idle()
        revs = await a.sessions.revisions("s1")
        assert [(r.revision, r.cut_offset, r.steering_text) for r in revs] == [
            (1, 5, "use the file explorer"),
            (2, 2, "actually, use search"),
        ]
