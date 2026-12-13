from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import logging
import sys
import threading
from collections.abc import Sequence
from typing import Any

from backend.core.schemas import AgentEvent, EventType, ExecutionMode
from backend.core.settings import Settings
from backend.l3_reasoning.key_vault import PROVIDER_ENV, KeyVault
from backend.runtime import Runtime, open_runtime

EXIT_CODES = {"completed": 0, "failed": 1, "halted": 2}


def _short(value: Any, limit: int = 140) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class Console:
    def __init__(self, runtime: Runtime, *, auto_approve: bool, show_thoughts: bool) -> None:
        self.rt = runtime
        self.auto_approve = auto_approve
        self.show_thoughts = show_thoughts
        self._in_thought = False
        self._prompt_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()

    def attach(self) -> None:
        self.rt.bus.subscribe(self.on_event, name="cli.printer")
        self.rt.bus.subscribe(self.on_permission, EventType.PERMISSION_REQUESTED, name="cli.ask")

    def write(self, text: str = "") -> None:
        if self._in_thought:
            sys.stdout.write("\n")
            self._in_thought = False
        print(text, flush=True)

    def on_event(self, event: AgentEvent) -> None:
        p = event.payload
        kind = event.type
        if kind is EventType.THOUGHT_CHUNK and self.show_thoughts:
            if not self._in_thought:
                sys.stdout.write("  (thinking) ")
                self._in_thought = True
            sys.stdout.write(p["text"].replace("\n", " "))
            sys.stdout.flush()
        elif kind is EventType.TOOL_CALL_REQUESTED:
            self.write(f"-> {p['name']} {_short(p['arguments'])}")
        elif kind is EventType.TOOL_RESULT:
            if p["ok"]:
                self.write(f"   ok ({p['duration_ms']:.0f} ms)")
            else:
                self.write(f"   failed: {_short(p['error'], 300)}")
        elif kind is EventType.NO_STATE_CHANGE:
            self.write("   ! no visible change after this action")
        elif kind is EventType.LOOP_DETECTED:
            self.write(f"   ! loop detected: {p.get('reason')}")
        elif kind is EventType.ERROR:
            self.write(f"   ~ model route failed, trying the next one ({p['error_type']})")
        elif kind is EventType.BUDGET_EXCEEDED:
            self.write(f"   $ daily budget reached (${p['spent_usd']:.4f}); paid models skipped")
        elif kind is EventType.EMERGENCY_HALT:
            self.write(f"## EMERGENCY HALT ({p['reason']})")

    def on_permission(self, event: AgentEvent) -> None:
        task = asyncio.get_running_loop().create_task(self._ask(event))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _ask(self, event: AgentEvent) -> None:
        call = event.payload["call"]
        call_id = event.correlation_id
        assert call_id is not None
        if self.auto_approve:
            self.write(f"   approved automatically (--yes): {call['name']}")
            self.rt.gate.resolve(call_id, True, by="cli --yes")
            return
        async with self._prompt_lock:
            question = (
                f"?? Allow {call['name']} {_short(call['arguments'], 200)} "
                f"(tier {call['risk_tier']})? [y/N] "
            )
            self.write()
            try:
                answer = await asyncio.wait_for(_ask_line(question), event.payload["timeout_s"])
            except TimeoutError:
                self.write("   (no answer in time; denied)")
                return
            self.rt.gate.resolve(call_id, answer.strip().lower() in {"y", "yes"}, by="cli")


def _ask_line(question: str) -> asyncio.Future[str]:
    loop = asyncio.get_running_loop()
    future: asyncio.Future[str] = loop.create_future()

    def worker() -> None:
        try:
            answer = input(question)
        except EOFError:
            answer = ""
        loop.call_soon_threadsafe(lambda: None if future.done() else future.set_result(answer))

    threading.Thread(target=worker, daemon=True, name="omnidesk-prompt").start()
    return future


async def cmd_run(args: argparse.Namespace, settings: Settings, gateway: Any) -> int:
    mode = ExecutionMode(args.mode) if args.mode else None
    async with open_runtime(
        settings,
        gateway=gateway,
        mode=mode,
        desktop=False if args.no_desktop else None,
        headless=not args.headful,
        hotkey=not args.no_hotkey,
    ) as rt:
        console = Console(rt, auto_approve=args.yes, show_thoughts=not args.quiet)
        console.attach()
        console.write(
            f"OmniDesk | mode={rt.state.mode.value} | workspace={rt.state.workspace_root}"
        )
        console.write("Press Ctrl+Alt+Esc to stop everything.\n")
        if args.command == "resume":
            run_id = args.run_id or await _latest_interrupted(rt)
            if run_id is None:
                console.write("Nothing to resume.")
                return 0
            result = await rt.orchestrator.resume(run_id)
        else:
            result = await rt.orchestrator.run(args.goal)
        await rt.bus.wait_idle()
        console.write()
        console.write(f"[{result.status}] {result.text or result.error or ''}".rstrip())
        console.write(
            f"run {result.run_id} | {result.steps} steps | plan: {result.plan_source} | "
            f"planner calls: {result.planner_calls}"
        )
        if result.error and ("routes" in result.error or "API key" in result.error):
            console.write(
                "Hint: add a key with `python -m backend.cli key set gemini` "
                "(or groq / openrouter), or start Ollama for the local fallback."
            )
        return EXIT_CODES[result.status]


async def _latest_interrupted(rt: Runtime) -> str | None:
    runs = await rt.sessions.interrupted_runs()
    return runs[0].id if runs else None


async def cmd_runs(args: argparse.Namespace, settings: Settings) -> int:
    from backend.l4_memory.db import Database
    from backend.l4_memory.session_db import SessionDB

    async with Database(settings.db_path) as db:
        sessions = SessionDB(db)
        runs = (
            await sessions.list_runs(limit=args.limit)
            if args.all
            else (await sessions.interrupted_runs())
        )
        if not runs:
            print("No runs." if args.all else "No interrupted runs.")
        for run in runs:
            print(
                f"{run.id}  {run.status:<9}  step {run.last_step:<3}  "
                f"{run.plan_source:<13}  {_short(run.goal, 70)}"
            )
        if args.run_id:
            for cp in await sessions.checkpoints(args.run_id):
                ok = (cp.result or {}).get("ok")
                print(
                    f"  step {cp.step:<3} {cp.status:<11} ok={ok!s:<5} "
                    f"{cp.tool_name} {_short(cp.arguments, 90)}"
                )
    return 0


async def cmd_skills(args: argparse.Namespace, settings: Settings) -> int:
    from backend.l4_memory.db import Database
    from backend.l4_memory.skill_store import HashingEmbedder, SkillStore

    async with Database(settings.db_path) as db:
        store = SkillStore(db, path=settings.data_dir / "skills", embedder=HashingEmbedder())
        if args.forget:
            await store.start()
            print("forgotten" if await store.forget(args.forget) else "no such skill")
            return 0
        skills = await store.all()
        if not skills:
            print("No skills yet. Successful runs and recordings create them.")
        for s in skills:
            state = "on " if s.enabled else "off"
            print(
                f"{s.id}  [{state}] uses={s.uses} fails={s.failures} "
                f"{s.source:<8} {s.goal_template}"
            )
    return 0


def cmd_key(args: argparse.Namespace) -> int:
    vault = KeyVault()
    if args.action == "list":
        for provider in PROVIDER_ENV:
            print(f"{provider:<11} {'set' if vault.has(provider) else '-'}")
        return 0
    if not args.provider:
        print("provider is required", file=sys.stderr)
        return 1
    if args.action == "delete":
        print("deleted" if vault.delete(args.provider) else "no stored key")
        return 0
    key = getpass.getpass(f"API key for {args.provider} (input hidden): ")
    vault.set(args.provider, key)
    print("stored in the OS keyring")
    return 0


async def cmd_record(args: argparse.Namespace, settings: Settings, gateway: Any) -> int:
    if sys.platform != "win32":
        print("recording needs Windows", file=sys.stderr)
        return 1
    from backend.l2_perception.screen_capture import MssBackend
    from backend.l2_perception.uia_tree import UIATree, WindowsUIABackend
    from backend.l4_memory.macro_recorder import MacroRecorder, PynputSource, SecretInRecordingError

    async with open_runtime(settings, gateway=gateway, hotkey=not args.no_hotkey) as rt:
        backend = WindowsUIABackend()
        try:
            uia = UIATree(backend)
            screen = MssBackend()
            recorder = MacroRecorder(
                geometry=screen.geometry, resolver=uia.element_at, source=PynputSource()
            )
            await recorder.start()
            print("Recording. Demonstrate the task, then press Ctrl+Alt+R to stop.")
            await recorder.wait_stop_requested()
            steps = await recorder.stop()
            for step in steps:
                print(f"  {step['tool']} {_short(step['arguments'])}")
            try:
                skill = await recorder.save(args.goal, rt.skills)
            except SecretInRecordingError as exc:
                print(str(exc))
                return 1
        finally:
            backend.close()
        if skill is None:
            print("Could not turn this goal into a reusable template; nothing saved.")
            return 1
        print(f"Saved skill {skill.id}: {skill.goal_template}")
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m backend.cli", description="OmniDesk agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def agent_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--mode", choices=[m.value for m in ExecutionMode])
        p.add_argument("--yes", action="store_true", help="approve every permission request")
        p.add_argument("--quiet", action="store_true", help="hide streamed thinking")
        p.add_argument("--no-desktop", action="store_true", help="disable desktop control tools")
        p.add_argument("--headful", action="store_true", help="show the browser window")
        p.add_argument("--no-hotkey", action="store_true", help="do not register Ctrl+Alt+Esc")

    run = sub.add_parser("run", help="run a task")
    run.add_argument("goal")
    agent_flags(run)
    resume = sub.add_parser("resume", help="resume an interrupted run (latest by default)")
    resume.add_argument("run_id", nargs="?")
    agent_flags(resume)

    runs = sub.add_parser("runs", help="list interrupted runs (or all with --all)")
    runs.add_argument("--all", action="store_true")
    runs.add_argument("--limit", type=int, default=20)
    runs.add_argument("--steps", dest="run_id", metavar="RUN_ID", help="show checkpoints of a run")

    skills = sub.add_parser("skills", help="list learned skills")
    skills.add_argument("--forget", metavar="SKILL_ID")

    key = sub.add_parser("key", help="manage API keys in the OS keyring")
    key.add_argument("action", choices=["set", "delete", "list"])
    key.add_argument("provider", nargs="?")

    record = sub.add_parser("record", help="record a demonstration as a skill (Windows)")
    record.add_argument("goal", help='goal text containing the values you type, e.g. "..."')
    record.add_argument("--no-hotkey", action="store_true")
    return parser


async def _dispatch(args: argparse.Namespace, settings: Settings, gateway: Any) -> int:
    if args.command in {"run", "resume"}:
        return await cmd_run(args, settings, gateway)
    if args.command == "runs":
        return await cmd_runs(args, settings)
    if args.command == "skills":
        return await cmd_skills(args, settings)
    if args.command == "record":
        return await cmd_record(args, settings, gateway)
    return cmd_key(args)


def main(argv: Sequence[str] | None = None, *, gateway: Any = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    agent_command = args.command in {"run", "resume", "record"}
    level = logging.WARNING if agent_command else settings.log_level.upper()
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    try:
        return asyncio.run(_dispatch(args, settings, gateway))
    except KeyboardInterrupt:
        print("\nStopped. Resume later with: python -m backend.cli resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
