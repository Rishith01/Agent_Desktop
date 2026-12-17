import asyncio
import contextlib
import json
import socket
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
import uvicorn
import websockets
from websockets.exceptions import InvalidStatus

from backend.api.server import AgentServer
from backend.core.schemas import ExecutionMode
from backend.core.settings import Settings
from backend.l3_reasoning.key_vault import KeyVault
from backend.runtime import open_runtime
from tests.llm_fakes import WAIT, FakeProvider, MemoryKeyring, chunk, tool_delta

MODEL = "ollama_chat/test"
ORIGIN = "http://localhost:1420"
ROUTES = """
[[roles.planner]]
name = "local-test"
model = "ollama_chat/test"
provider = "ollama"

[[roles.planner]]
name = "byok-claude"
model = "anthropic/claude-test"
provider = "anthropic"
tier = "byok"
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_call(path: str, content: str, call_id: str = "c1") -> list[Any]:
    args = json.dumps({"path": path, "content": content})
    return [
        chunk(reasoning="I should write the file."),
        chunk(tool_calls=[tool_delta(0, id=call_id, name="files_write", args=args)]),
        chunk(usage=(120, 30)),
    ]


def final(text: str) -> list[Any]:
    return [chunk(content=text), chunk(usage=(150, 10))]


class Harness:
    def __init__(self, server: AgentServer, port: int, provider: FakeProvider) -> None:
        self.server = server
        self.port = port
        self.provider = provider
        self.http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}")

    def ws(self, origin: str | None = ORIGIN) -> Any:
        headers = {"Origin": origin} if origin else {}
        return websockets.connect(f"ws://127.0.0.1:{self.port}/ws", additional_headers=headers)


class Inbox:
    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self.seen: list[dict[str, Any]] = []

    async def send(self, **payload: Any) -> None:
        await self.ws.send(json.dumps(payload))

    async def wait(self, pred: Callable[[dict[str, Any]], bool], limit: float = 10) -> dict:
        for msg in self.seen:
            if pred(msg):
                return msg
        async with asyncio.timeout(limit):
            while True:
                msg = json.loads(await self.ws.recv())
                self.seen.append(msg)
                if pred(msg):
                    return msg

    async def event(self, kind: str, limit: float = 10) -> dict:
        msg = await self.wait(lambda m: m["type"] == "event" and m["event"]["type"] == kind, limit)
        return msg["event"]


def is_type(kind: str) -> Callable[[dict[str, Any]], bool]:
    return lambda m: m["type"] == kind


@contextlib.asynccontextmanager
async def harness(
    tmp_path, *, voice_factory=None, screen=None, dictation=None
) -> AsyncIterator[Harness]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    routes = tmp_path / "models.toml"
    routes.write_text(ROUTES)
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path / "ws",
        data_dir=tmp_path / "data",
        embedder="hash",
        models_config=routes,
        default_mode=ExecutionMode.AUTO,
        reasoning="step",
    )
    provider = FakeProvider()
    vault = KeyVault(backend=MemoryKeyring(), env={})
    async with open_runtime(
        settings, hotkey=False, desktop=False, vault=vault, completion_fn=provider
    ) as rt:
        server = AgentServer(rt, voice_factory=voice_factory, screen=screen, dictation=dictation)
        port = free_port()
        web = uvicorn.Server(
            uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error")
        )
        web.install_signal_handlers = lambda: None
        serving = asyncio.get_running_loop().create_task(web.serve())
        while not web.started:
            await asyncio.sleep(0.02)
        h = Harness(server, port, provider)
        try:
            async with server:
                yield h
        finally:
            await h.http.aclose()
            web.should_exit = True
            await serving


async def test_origin_guard_blocks_foreign_pages(tmp_path) -> None:
    async with harness(tmp_path) as h:
        with pytest.raises(InvalidStatus) as info:
            async with h.ws(origin="https://evil.example"):
                pass
        assert info.value.response.status_code == 403
        bad = await h.http.get("/api/state", headers={"Origin": "https://evil.example"})
        assert bad.status_code == 403
        ok = await h.http.get("/api/state", headers={"Origin": ORIGIN})
        assert ok.status_code == 200
        assert ok.headers["access-control-allow-origin"] == ORIGIN
        assert (await h.http.get("/api/health")).json() == {"ok": True}
        for origin in ("tauri://localhost", "http://tauri.localhost", None):
            async with h.ws(origin=origin) as ws:
                assert json.loads(await ws.recv())["type"] == "hello"


async def test_manual_mode_approval_to_verified_with_token_count(tmp_path) -> None:
    async with harness(tmp_path) as h:
        h.provider.script(MODEL, write_call("hello.txt", "hi there"), final("Wrote hello.txt."))
        async with h.ws() as ws:
            inbox = Inbox(ws)
            hello = await inbox.wait(is_type("hello"))
            assert hello["state"]["mode"] == "auto"
            assert hello["state"]["usage"]["tokens"] == 0

            await inbox.send(type="mode", mode="manual")
            state = await inbox.wait(
                lambda m: m["type"] == "state" and m["state"]["mode"] == "manual"
            )
            assert state["state"]["busy"] is False

            await inbox.send(type="message", text="write hello.txt")
            ack = await inbox.wait(lambda m: m["type"] == "ack" and m["for"] == "message")
            assert ack["verdict"] == "started"
            thought = await inbox.event("thought_chunk")
            assert thought["payload"]["text"] == "I should write the file."

            request = await inbox.event("permission_requested")
            call = request["payload"]["call"]
            assert call["name"] == "files_write"
            assert request["payload"]["mode"] == "manual"
            snap = (await h.http.get("/api/state")).json()
            assert [p["call"]["id"] for p in snap["pending"]] == [call["id"]]

            await inbox.send(type="approval", call_id=call["id"], approved=True)
            granted = await inbox.event("permission_granted")
            assert granted["payload"]["decided_by"] == "ui"
            result = await inbox.event("tool_result")
            assert result["payload"]["ok"] is True
            assert result["payload"]["verified"] is True
            usage = await inbox.event("usage_recorded")
            assert usage["payload"]["prompt_tokens"] == 120

            done = await inbox.wait(lambda m: m["type"] == "run" and m.get("status") != "running")
            assert done["status"] == "completed"
            assert done["text"] == "Wrote hello.txt."
            final_state = await inbox.wait(
                lambda m: m["type"] == "state" and m["state"]["usage"]["tokens"] == 310
            )
            assert final_state["state"]["busy"] is False
        assert (tmp_path / "ws" / "hello.txt").read_text() == "hi there"

        runs = (await h.http.get("/api/runs")).json()
        assert runs[0]["goal"] == "write hello.txt"
        assert runs[0]["status"] == "completed"
        detail = (await h.http.get(f"/api/runs/{runs[0]['id']}")).json()
        assert detail["result_text"] == "Wrote hello.txt."
        assert all(m["role"] != "system" for m in detail["messages"])
        roles = [m["role"] for m in detail["messages"]]
        assert roles == ["user", "assistant", "tool", "assistant"]
        assert detail["messages"][1]["tool_calls"][0]["function"]["name"] == "files_write"
        assert json.loads(detail["messages"][2]["content"])["output"]["verified"] is True
        assert detail["messages"][-1]["content"] == "Wrote hello.txt."
        assert (await h.http.get("/api/runs/nope")).status_code == 404

        skills = (await h.http.get("/api/skills")).json()
        assert len(skills) == 1
        assert (await h.http.delete(f"/api/skills/{skills[0]['id']}")).json() == {"ok": True}
        assert (await h.http.get("/api/skills")).json() == []
        assert (await h.http.delete("/api/skills/nope")).status_code == 404


async def test_denied_approval_and_busy(tmp_path) -> None:
    async with harness(tmp_path) as h:
        h.provider.script(MODEL, write_call("x.txt", "x"), final("Skipped it."))
        async with h.ws() as ws:
            inbox = Inbox(ws)
            await inbox.send(type="mode", mode="manual")
            await inbox.send(type="message", text="write x")
            request = await inbox.event("permission_requested")
            await inbox.send(type="message", text="another")
            busy = await inbox.wait(
                lambda m: m["type"] == "ack" and m["for"] == "message" and m["verdict"] == "busy"
            )
            assert busy
            await inbox.send(
                type="approval", call_id=request["payload"]["call"]["id"], approved=False
            )
            denied = await inbox.event("permission_denied")
            assert denied["payload"]["decided_by"] == "ui"
            done = await inbox.wait(is_type("run"))
            assert done["status"] == "completed"
            await inbox.send(type="approval", call_id="gone", approved=True)
            late = await inbox.wait(lambda m: m["type"] == "ack" and m.get("call_id") == "gone")
            assert late["ok"] is False
        assert not (tmp_path / "ws" / "x.txt").exists()


async def test_halt_and_resume(tmp_path) -> None:
    async with harness(tmp_path) as h:
        h.provider.script(MODEL, [chunk(reasoning="thinking"), WAIT])
        async with h.ws() as ws:
            inbox = Inbox(ws)
            await inbox.send(type="message", text="slow task")
            await inbox.event("thought_chunk")
            await inbox.send(type="halt")
            await inbox.event("emergency_halt")
            done = await inbox.wait(is_type("run"))
            assert done["status"] in {"halted", "failed"}
            await inbox.wait(lambda m: m["type"] == "state" and m["state"]["halted"])
            inbox.seen.clear()
            await inbox.send(type="message", text="again")
            refused = await inbox.wait(lambda m: m["type"] == "ack" and m["for"] == "message")
            assert refused["verdict"] == "halted"
            await inbox.send(type="resume")
            await inbox.wait(lambda m: m["type"] == "state" and not m["state"]["halted"])


async def test_steer_a_live_thought(tmp_path) -> None:
    async with harness(tmp_path) as h:
        h.provider.script(
            MODEL,
            [chunk(reasoning="Plan: delete "), chunk(reasoning="everything"), WAIT],
            final("Only removed temp files."),
        )
        async with h.ws() as ws:
            inbox = Inbox(ws)
            await inbox.send(type="message", text="clean up")
            await inbox.wait(
                lambda m: (
                    m["type"] == "event"
                    and m["event"]["type"] == "thought_chunk"
                    and m["event"]["payload"]["text"] == "everything"
                )
            )
            stream_id = inbox.seen[-1]["event"]["payload"]["stream_id"]
            await inbox.send(
                type="steer", stream_id=stream_id, cut_offset=13, text="temp files only"
            )
            ack = await inbox.wait(lambda m: m["type"] == "ack" and m["for"] == "steer")
            assert ack == {
                "type": "ack",
                "for": "steer",
                "ok": True,
                "stream_id": stream_id,
                "cut_offset": 13,
            }
            steered = await inbox.event("thought_steered")
            assert steered["payload"]["kept_prefix"] == "Plan: delete "
            done = await inbox.wait(is_type("run"))
            assert done["text"] == "Only removed temp files."
            await inbox.send(type="steer", stream_id=stream_id, cut_offset=0, text="late")
            late = await inbox.wait(
                lambda m: m["type"] == "ack" and m["for"] == "steer" and not m["ok"]
            )
            assert "finished" in late["error"]


async def test_model_pin_pro_and_keys(tmp_path) -> None:
    async with harness(tmp_path) as h:
        models = (await h.http.get("/api/models")).json()
        assert models["pro"] is False and models["pinned"] is None
        routes = {r["name"]: r for r in models["routes"]}
        assert routes["local-test"]["has_key"] is True
        assert routes["byok-claude"] == {
            "name": "byok-claude",
            "model": "anthropic/claude-test",
            "provider": "anthropic",
            "tier": "byok",
            "has_key": False,
            "cooldown_s": 0.0,
        }
        async with h.ws() as ws:
            inbox = Inbox(ws)
            await inbox.send(type="model", route="byok-claude", pro=True)
            state = await inbox.wait(lambda m: m["type"] == "state" and m["state"]["model"])
            assert state["state"]["model"] == "byok-claude"
            assert state["state"]["pro"] is True
            await inbox.send(type="model", route="nope")
            error = await inbox.wait(is_type("error"))
            assert "nope" in error["error"]
            await inbox.send(type="mode", mode="sideways")
            assert (
                "sideways"
                in (await inbox.wait(lambda m: m["type"] == "error" and "sideways" in m["error"]))[
                    "error"
                ]
            )
            await inbox.send(type="model", route=None)
            await inbox.wait(lambda m: m["type"] == "state" and m["state"]["model"] is None)

        keys = {k["provider"]: k["set"] for k in (await h.http.get("/api/keys")).json()}
        assert keys == {
            "gemini": False,
            "groq": False,
            "openrouter": False,
            "anthropic": False,
            "openai": False,
        }
        put = await h.http.put("/api/keys/anthropic", json={"key": "sk-ant-secret-123"})
        assert put.json() == {"provider": "anthropic", "set": True}
        assert "secret" not in (await h.http.get("/api/keys")).text
        assert (await h.http.get("/api/models")).json()["routes"][1]["has_key"] is True
        assert (
            await h.http.put("/api/keys/bad name!", json={"key": "12345678"})
        ).status_code == 400
        assert (await h.http.put("/api/keys/groq", json={"key": "short"})).status_code == 422
        gone = await h.http.delete("/api/keys/anthropic")
        assert gone.json() == {"provider": "anthropic", "removed": True, "set": False}


async def test_mcp_toggle_usage_and_screen(tmp_path) -> None:
    async def screen() -> bytes:
        return b"\x89PNG fake"

    async with harness(tmp_path, screen=screen) as h:
        servers = {s["namespace"]: s for s in (await h.http.get("/api/mcp")).json()}
        assert servers["files"]["mounted"] is True
        tools = {t["name"]: t["tier"] for t in servers["files"]["tools"]}
        assert tools["files_read"] == 0 and tools["files_delete"] == 2
        off = await h.http.post("/api/mcp/files", json={"enabled": False})
        assert off.json() == {"namespace": "files", "mounted": False}
        on = await h.http.post("/api/mcp/files", json={"enabled": True})
        assert on.json()["mounted"] is True
        assert (await h.http.post("/api/mcp/nope", json={"enabled": True})).status_code == 404

        usage = (await h.http.get("/api/usage")).json()
        assert usage["session"] == {"tokens": 0, "cost_usd": 0.0}

        shot = await h.http.get("/api/screen")
        assert shot.content == b"\x89PNG fake"
        assert shot.headers["content-type"] == "image/png"

    async with harness(tmp_path / "b") as h:
        assert (await h.http.get("/api/screen")).status_code == 503


async def test_voice_toggle(tmp_path) -> None:
    started: list[Any] = []

    class Handle:
        stopped = False

        async def stop(self) -> None:
            Handle.stopped = True

    async def factory(server: AgentServer) -> Handle:
        if started:
            raise RuntimeError("voice models missing; run voice-setup")
        started.append(server)
        return Handle()

    async with harness(tmp_path, voice_factory=factory) as h, h.ws() as ws:
        inbox = Inbox(ws)
        hello = await inbox.wait(is_type("hello"))
        assert hello["state"]["voice"] == {"enabled": False, "available": True, "error": None}
        await inbox.send(type="voice", enabled=True)
        await inbox.wait(lambda m: m["type"] == "state" and m["state"]["voice"]["enabled"])
        await inbox.send(type="voice", enabled=False)
        await inbox.wait(lambda m: m["type"] == "state" and not m["state"]["voice"]["enabled"])
        assert Handle.stopped
        await inbox.send(type="voice", enabled=True)
        failed = await inbox.wait(lambda m: m["type"] == "state" and m["state"]["voice"]["error"])
        assert "voice-setup" in failed["state"]["voice"]["error"]
        assert failed["state"]["voice"]["enabled"] is False


async def test_voice_responder_runs_through_the_agent(tmp_path) -> None:
    async with harness(tmp_path) as h:
        h.provider.script(MODEL, final("It is 5 pm."))
        assert await h.server.respond("what time is it") == "It is 5 pm."
        h.provider.script(MODEL, [chunk(reasoning="x"), WAIT])
        await h.server.submit("long")
        assert await h.server.respond("hello") == "I'm still working on the last task."
        await h.server.halt()
        await h.server.wait_idle()
        assert await h.server.respond("hello") == "I'm stopped. Resume me from the app first."


async def test_bad_messages_get_errors(tmp_path) -> None:
    async with harness(tmp_path) as h, h.ws() as ws:
        inbox = Inbox(ws)
        await ws.send("not json")
        assert (await inbox.wait(is_type("error")))["error"] == "invalid JSON"
        await ws.send("[1, 2]")
        assert (
            "object"
            in (await inbox.wait(lambda m: m["type"] == "error" and "object" in m["error"]))[
                "error"
            ]
        )
        await inbox.send(type="teleport")
        await inbox.wait(lambda m: m["type"] == "error" and "teleport" in m["error"])
        await inbox.send(type="ping")
        await inbox.wait(is_type("pong"))
        await inbox.send(type="message", text="   ")
        empty = await inbox.wait(lambda m: m["type"] == "ack" and m["for"] == "message")
        assert empty["verdict"] == "empty"


async def test_delete_chats(tmp_path) -> None:
    async with harness(tmp_path) as h:
        h.provider.script(MODEL, final("One."), final("Two."), [chunk(reasoning="x"), WAIT])
        assert await h.server.respond("first") == "One."
        assert await h.server.respond("second") == "Two."
        runs = (await h.http.get("/api/runs")).json()
        assert [r["goal"] for r in runs] == ["second", "first"]

        assert (await h.http.delete(f"/api/runs/{runs[1]['id']}")).json() == {"ok": True}
        assert [r["goal"] for r in (await h.http.get("/api/runs")).json()] == ["second"]
        assert (await h.http.get(f"/api/runs/{runs[1]['id']}")).status_code == 404
        assert (await h.http.delete("/api/runs/nope")).status_code == 404

        await h.server.submit("busy one")
        for _ in range(100):
            live = [r for r in (await h.http.get("/api/runs")).json() if r["status"] == "running"]
            if live:
                break
            await asyncio.sleep(0.02)
        refused = await h.http.delete(f"/api/runs/{live[0]['id']}")
        assert refused.status_code == 409
        assert (await h.http.delete("/api/runs")).status_code == 405

        await h.server.halt()
        await h.server.wait_idle()
        assert h.server.last_run["status"] == "halted"


async def test_models_check_command(tmp_path, capsys) -> None:
    from backend import cli
    from backend.l3_reasoning.key_vault import KeyVault as RealVault

    routes = tmp_path / "models.toml"
    routes.write_text(
        ROUTES
        + """
[[roles.planner]]
name = "groq-test"
model = "groq/test"
provider = "groq"

[[roles.router]]
name = "local-test"
model = "ollama_chat/test"
provider = "ollama"
"""
    )
    settings = Settings(_env_file=None, data_dir=tmp_path, models_config=routes)
    calls: list[dict[str, Any]] = []

    class NotFoundError(Exception):
        status_code = 404

    async def fake(**options: Any) -> Any:
        calls.append(options)
        if options["model"] == "groq/test":
            raise NotFoundError(
                "litellm.NotFoundError: GroqException - The model `test` does not exist"
            )
        return {"choices": []}

    vault = RealVault(backend=MemoryKeyring(), env={"GROQ_API_KEY": "gsk_123456789"})
    original = cli.KeyVault
    cli.KeyVault = lambda: vault  # type: ignore[assignment]
    try:
        args = cli.build_parser().parse_args(["models", "--all"])
        code = await cli.cmd_models(args, settings, completion=fake)
    finally:
        cli.KeyVault = original  # type: ignore[assignment]
    out = capsys.readouterr().out
    assert code == 0
    assert "local-test               ok" in out
    assert "byok-claude              skipped - no anthropic key" in out
    assert "groq-test                FAILED  The model `test` does not exist" in out
    assert "(checked above)" in out
    assert "1 model(s) working." in out
    assert calls[1]["api_key"] == "gsk_123456789"
    assert all(c["max_tokens"] == 200 for c in calls)


def test_brief_error_is_short_and_readable() -> None:
    from backend.l3_reasoning.gateway import brief_error

    raw = (
        "litellm.MidStreamFallbackError: litellm.ServiceUnavailableError: "
        "Vertex_ai_betaException - "
        'b\'{\\n "error": {\\n "code": 503,\\n "message": "This model is currently experiencing '
        'high demand.",\\n "status": "UNAVAILABLE"}}\' Original exception: ServiceUnavailableError'
    )
    assert brief_error("gemini", Exception(raw), 503) == (
        "gemini failed (503): This model is currently experiencing high demand. "
        "Trying the next model."
    )
    long = brief_error("x", Exception("y" * 500), None)
    assert len(long) < 220 and long.endswith("… Trying the next model.")
    assert brief_error("x", ValueError(""), None) == "x failed: ValueError Trying the next model."


async def test_chat_folders(tmp_path) -> None:
    async with harness(tmp_path) as h:
        h.provider.script(MODEL, final("One."), final("Two."))
        await h.server.respond("first")
        await h.server.respond("second")
        runs = {r["goal"]: r for r in (await h.http.get("/api/runs")).json()}
        assert runs["first"]["folder_id"] is None

        work = (await h.http.post("/api/folders", json={"name": "  Work  "})).json()
        assert work["name"] == "Work"
        assert (await h.http.post("/api/folders", json={"name": "   "})).status_code == 400
        assert (await h.http.post("/api/folders", json={"name": ""})).status_code == 422
        moved = await h.http.patch(
            f"/api/runs/{runs['first']['id']}", json={"folder_id": work["id"]}
        )
        assert moved.json() == {"id": runs["first"]["id"], "folder_id": work["id"]}
        by_goal = {r["goal"]: r["folder_id"] for r in (await h.http.get("/api/runs")).json()}
        assert by_goal == {"first": work["id"], "second": None}
        missing = await h.http.patch(f"/api/runs/{runs['first']['id']}", json={"folder_id": "nope"})
        assert missing.status_code == 404
        assert (await h.http.patch("/api/runs/nope", json={"folder_id": None})).status_code == 404

        renamed = await h.http.patch(f"/api/folders/{work['id']}", json={"name": "Office"})
        assert renamed.json() == {"id": work["id"], "name": "Office"}
        assert [f["name"] for f in (await h.http.get("/api/folders")).json()] == ["Office"]
        assert (await h.http.patch("/api/folders/nope", json={"name": "x"})).status_code == 404

        assert (await h.http.delete(f"/api/folders/{work['id']}")).json() == {"ok": True}
        assert (await h.http.get("/api/folders")).json() == []
        assert {r["folder_id"] for r in (await h.http.get("/api/runs")).json()} == {None}
        assert (await h.http.delete(f"/api/folders/{work['id']}")).status_code == 404


class FakeSource:
    def __init__(self, seconds: float = 1.0) -> None:
        import numpy as np

        t = np.arange(int(16_000 * seconds)) / 16_000
        self.audio = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    async def run(self, hub: Any) -> None:
        for i in range(0, len(self.audio), 512):
            hub.publish(self.audio[i : i + 512])
            await asyncio.sleep(0.002)
        await asyncio.sleep(3600)


class FakeSTT:
    def __init__(self) -> None:
        self.heard: list[int] = []

    async def transcribe(self, audio: Any) -> Any:
        from backend.l1_io.stt import Transcript

        self.heard.append(len(audio))
        return Transcript(text="um so open the the notes folder")


def dictation(source: Any = None, stt: FakeSTT | None = None):
    from backend.api.dictation import MicDictation

    engine = stt or FakeSTT()

    async def factory() -> FakeSTT:
        return engine

    return MicDictation(source_factory=source or FakeSource, stt_factory=factory), engine


async def test_mic_dictation_streams_levels_then_transcript(tmp_path) -> None:
    mic, stt = dictation()
    async with harness(tmp_path, dictation=mic) as h:
        async with h.ws() as ws:
            inbox = Inbox(ws)
            hello = await inbox.wait(is_type("hello"))
            assert hello["state"]["api_version"] == 2
            assert hello["state"]["mic_available"] is True
            await inbox.send(type="record", action="start")
            await inbox.wait(lambda m: m == {"type": "mic", "state": "recording"})
            level = await inbox.wait(is_type("mic_level"))
            assert 0.3 < level["level"] <= 1.0
            await asyncio.sleep(0.6)
            await inbox.send(type="record", action="stop")
            await inbox.wait(lambda m: m["type"] == "mic" and m["state"] == "transcribing")
            transcript = await inbox.wait(is_type("transcript"))
            assert transcript["text"] == "so open the notes folder"
            await inbox.wait(lambda m: m["type"] == "mic" and m["state"] == "idle")
        assert 8_000 < stt.heard[0] <= 16_000


async def test_mic_cancel_short_and_errors(tmp_path) -> None:
    mic, stt = dictation()
    async with harness(tmp_path, dictation=mic) as h:
        async with h.ws() as ws:
            inbox = Inbox(ws)
            await inbox.send(type="record", action="start")
            await inbox.wait(lambda m: m == {"type": "mic", "state": "recording"})
            await inbox.send(type="record", action="cancel")
            await inbox.wait(lambda m: m == {"type": "mic", "state": "idle"})
            assert not any(m["type"] == "transcript" for m in inbox.seen)

            inbox.seen.clear()
            await inbox.send(type="record", action="start")
            await inbox.wait(lambda m: m == {"type": "mic", "state": "recording"})
            await inbox.send(type="record", action="stop")
            short = await inbox.wait(is_type("transcript"))
            assert short["text"] == ""
            await inbox.send(type="record", action="rewind")
            await inbox.wait(lambda m: m["type"] == "error" and "rewind" in m["error"])
        assert stt.heard == []

    def broken() -> Any:
        raise OSError("no input device")

    mic2, _ = dictation(source=broken)
    async with harness(tmp_path / "b", dictation=mic2) as h, h.ws() as ws:
        inbox = Inbox(ws)
        await inbox.send(type="record", action="start")
        err = await inbox.wait(lambda m: m["type"] == "mic" and m["state"] == "error")
        assert "no input device" in err["error"]

    async with harness(tmp_path / "c") as h, h.ws() as ws:
        inbox = Inbox(ws)
        await inbox.send(type="record", action="start")
        err = await inbox.wait(lambda m: m["type"] == "mic" and m["state"] == "error")
        assert err["error"] == "microphone is not available"


async def test_stop_button_cancels_only_the_task(tmp_path) -> None:
    async with harness(tmp_path) as h:
        h.provider.script(MODEL, [chunk(reasoning="thinking"), WAIT], final("Back again."))
        async with h.ws() as ws:
            inbox = Inbox(ws)
            await inbox.send(type="message", text="long task")
            await inbox.event("thought_chunk")
            await inbox.send(type="cancel")
            done = await inbox.wait(is_type("run"))
            assert done["status"] == "cancelled"
            state = await inbox.wait(lambda m: m["type"] == "state" and not m["state"]["busy"])
            assert state["state"]["halted"] is False
            assert not any(
                m["type"] == "event" and m["event"]["type"] == "emergency_halt" for m in inbox.seen
            )
            runs = (await h.http.get("/api/runs")).json()
            assert runs[0]["status"] == "halted"
            detail = (await h.http.get(f"/api/runs/{runs[0]['id']}")).json()
            assert detail["error"] == "stopped by you"

            inbox.seen.clear()
            await inbox.send(type="message", text="next task")
            again = await inbox.wait(is_type("run"))
            assert again["status"] == "completed" and again["text"] == "Back again."
            await inbox.send(type="cancel")
            await inbox.send(type="ping")
            await inbox.wait(is_type("pong"))
