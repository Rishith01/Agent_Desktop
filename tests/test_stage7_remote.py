import asyncio
import contextlib
import io
import socket
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from backend.core.bus import EventBus
from backend.core.schemas import AgentEvent, EventType, ExecutionMode, Layer, RiskTier, ToolCall
from backend.core.state import AgentState
from backend.l1_io.channels import (
    ApprovalRequest,
    ChannelBridge,
    IncomingMessage,
    Reply,
    SenderAllowlist,
    Verdict,
    decode_voice_note,
    encode_voice_note,
)
from backend.l1_io.stt import Transcript
from backend.l1_io.telegram_adapter import (
    TelegramAdapter,
    approval_keyboard,
    parse_callback,
    split_text,
)
from backend.l1_io.tts import AudioChunk
from backend.l1_io.ws_gateway import CustomWSGateway
from backend.l6_verification.permission_gate import PermissionGate

OWNER = "42"
STRANGER = "666"
WS_TOKEN = "t" * 32


class FakeAdapter:
    name = "fake"

    def __init__(self) -> None:
        self.bridge: ChannelBridge | None = None
        self.sent: list[tuple[str, Reply]] = []
        self.approvals: list[ApprovalRequest] = []
        self.closed: list[tuple[str, str]] = []
        self.on_approval: Any = None
        self.replied = asyncio.Event()

    async def start(self, bridge: ChannelBridge) -> None:
        self.bridge = bridge

    async def stop(self) -> None:
        pass

    async def send(self, chat_id: str, reply: Reply) -> None:
        self.sent.append((chat_id, reply))
        self.replied.set()

    async def request_approval(self, request: ApprovalRequest) -> None:
        self.approvals.append(request)
        if self.on_approval is not None:
            self.on_approval(request)

    async def approval_closed(self, call_id: str, outcome: str) -> None:
        self.closed.append((call_id, outcome))

    def texts(self) -> list[str]:
        return [r.text for _, r in self.sent]


class Runner:
    def __init__(self, answer: str = "done", delay: float = 0.0) -> None:
        self.answer = answer
        self.delay = delay
        self.goals: list[str] = []

    async def __call__(self, text: str, msg: IncomingMessage) -> str:
        self.goals.append(text)
        await asyncio.sleep(self.delay)
        return self.answer


class FakeSTT:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    async def transcribe(self, audio: np.ndarray) -> Transcript:
        self.calls += 1
        return Transcript(text=self.text)


class FakeTTS:
    async def stream(self, text: str):
        for _ in range(2):
            yield AudioChunk(samples=np.zeros(11_025, np.float32) + 0.01, rate=22_050, text=text)


def message(text: str = "open notepad", sender: str = OWNER, **kw: Any) -> IncomingMessage:
    return IncomingMessage(channel="fake", sender_id=sender, chat_id=sender, text=text, **kw)


def tone(seconds: float = 1.0, rate: int = 48_000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


@pytest.fixture
def adapter() -> FakeAdapter:
    return FakeAdapter()


def make_bridge(adapter: FakeAdapter, runner: Runner | None = None, **kw: Any) -> ChannelBridge:
    bridge = ChannelBridge(
        allowlist=SenderAllowlist({"fake": [OWNER]}), runner=runner or Runner(), **kw
    )
    bridge.add(adapter)
    return bridge


def test_allowlist() -> None:
    allow = SenderAllowlist({"telegram": [123, " 456 ", ""], "ws": ["*"]})
    assert allow.allows("telegram", 123)
    assert allow.allows("telegram", "456")
    assert not allow.allows("telegram", 789)
    assert not allow.allows("other", 123)
    assert allow.allows("ws", "anyone")
    assert allow.members("telegram") == ["123", "456"]
    assert allow.members("ws") == []


async def test_unauthorized_sender_is_dropped_before_anything_runs(adapter: FakeAdapter) -> None:
    async with EventBus() as bus:
        seen: list[AgentEvent] = []
        bus.subscribe(seen.append, name="spy")
        runner, stt = Runner(), FakeSTT("delete everything")
        bridge = make_bridge(adapter, runner, bus=bus, stt=stt)
        await bridge.start()
        verdict = await bridge.handle(message("delete everything", sender=STRANGER))
        voice = await bridge.handle(message("", sender=STRANGER, audio=np.zeros(16_000)))
        await bridge.wait_idle()
        await bus.wait_idle()
        await bridge.stop()

    assert verdict is Verdict.FORBIDDEN
    assert voice is Verdict.FORBIDDEN
    assert bridge.rejected == 2
    assert runner.goals == []
    assert stt.calls == 0
    assert adapter.sent == []
    assert seen == []


async def test_authorized_text_runs_and_replies_with_screenshot(adapter: FakeAdapter) -> None:
    async def shot() -> bytes:
        return b"png"

    runner = Runner("Opened Notepad.")
    bridge = make_bridge(adapter, runner, screenshot=shot)
    assert await bridge.handle(message("open notepad")) is Verdict.STARTED
    await bridge.wait_idle()
    assert runner.goals == ["open notepad"]
    chat, reply = adapter.sent[-1]
    assert chat == OWNER
    assert reply.text == "Opened Notepad."
    assert reply.photo == b"png"
    assert reply.voice is None


async def test_second_task_while_busy_is_refused(adapter: FakeAdapter) -> None:
    bridge = make_bridge(adapter, Runner(delay=0.2))
    assert await bridge.handle(message("first")) is Verdict.STARTED
    assert await bridge.handle(message("second")) is Verdict.BUSY
    assert "Busy with: first" in adapter.texts()[-1]
    await bridge.wait_idle()


async def test_voice_note_is_transcribed_and_answered_by_voice(adapter: FakeAdapter) -> None:
    runner = Runner("It is sunny.")
    bridge = make_bridge(adapter, runner, stt=FakeSTT("what's the weather"), tts=FakeTTS())
    await bridge.handle(message("", audio=np.zeros(16_000, np.float32)))
    await bridge.wait_idle()
    assert runner.goals == ["what's the weather"]
    assert adapter.texts()[0] == 'Heard: "what\'s the weather"'
    final = adapter.sent[-1][1]
    assert final.text == "It is sunny."
    assert final.voice is not None
    decoded, rate = sf.read(io.BytesIO(final.voice), dtype="float32")
    assert rate == 48_000
    assert abs(len(decoded) / rate - 1.0) < 0.1


async def test_voice_note_without_stt_asks_for_text(adapter: FakeAdapter) -> None:
    runner = Runner()
    bridge = make_bridge(adapter, runner)
    assert await bridge.handle(message("", audio=np.zeros(10))) is Verdict.IGNORED
    assert runner.goals == []
    assert "type" in adapter.texts()[0]


def test_voice_note_codec_roundtrip() -> None:
    encoded = encode_voice_note(tone(1.0, 24_000), 24_000)
    assert encoded[:4] == b"OggS"
    decoded = decode_voice_note(encoded)
    assert decoded.dtype == np.float32
    assert abs(len(decoded) - 16_000) < 800
    assert 0.1 < np.abs(decoded).max() < 0.5


async def remote_runtime(tmp_path, mode=ExecutionMode.AUTO, timeout_s=5.0):
    bus = await EventBus().start()
    state = AgentState(workspace_root=tmp_path, mode=mode, bus=bus)
    state.bind_loop()
    gate = PermissionGate(state, bus=bus, timeout_s=timeout_s)
    return bus, state, gate


def sensitive_runner(gate: PermissionGate, results: list[Any]):
    async def run(text: str, msg: IncomingMessage) -> str:
        call = ToolCall(name="shell.run", arguments={"cmd": "del report.txt"}, risk_tier=2)
        outcome = await gate.request(call, summary="Delete report.txt")
        results.append(outcome)
        return "ran it" if outcome.approved else "skipped it"

    return run


async def test_remote_tier2_approval_round_trip(adapter: FakeAdapter, tmp_path) -> None:
    bus, state, gate = await remote_runtime(tmp_path)
    results: list[Any] = []
    bridge = make_bridge(adapter, None, gate=gate, state=state, bus=bus)
    bridge.runner = sensitive_runner(gate, results)
    decisions: list[bool] = []

    def press(request: ApprovalRequest) -> None:
        decisions.append(bridge.decide("fake", STRANGER, request.call_id, True))
        decisions.append(bridge.decide("fake", OWNER, request.call_id, True))
        decisions.append(bridge.decide("fake", OWNER, request.call_id, False))

    adapter.on_approval = press
    async with bridge:
        await bridge.handle(message("clean up"))
        await bridge.wait_idle()
        await bus.wait_idle()
    await bus.close()

    assert decisions == [False, True, False]
    request = adapter.approvals[0]
    assert (request.tool, request.tier, request.summary) == ("shell.run", 2, "Delete report.txt")
    assert "Delete report.txt" in request.describe()
    assert results[0].approved
    assert results[0].decided_by == "fake:42"
    assert adapter.closed == [(request.call_id, "Approved by fake:42.")]
    assert adapter.texts()[-1] == "ran it"


async def test_remote_denial_and_timeout(adapter: FakeAdapter, tmp_path) -> None:
    bus, state, gate = await remote_runtime(tmp_path, timeout_s=0.2)
    results: list[Any] = []
    bridge = make_bridge(adapter, None, gate=gate, state=state, bus=bus)
    bridge.runner = sensitive_runner(gate, results)
    adapter.on_approval = lambda r: bridge.decide("fake", OWNER, r.call_id, False)
    async with bridge:
        await bridge.handle(message("clean up"))
        await bridge.wait_idle()
        adapter.on_approval = None
        await bridge.handle(message("clean up again"))
        await bridge.wait_idle()
        await bus.wait_idle()
    await bus.close()

    assert [r.approved for r in results] == [False, False]
    assert results[1].decided_by == "timeout"
    assert adapter.closed[0][1] == "Denied by fake:42."
    assert adapter.closed[1][1] == "Timed out (denied)."
    assert adapter.texts()[-1] == "skipped it"


async def test_policy_allowed_calls_send_no_prompts(adapter: FakeAdapter, tmp_path) -> None:
    bus, state, gate = await remote_runtime(tmp_path, mode=ExecutionMode.AUTONOMOUS)
    results: list[Any] = []
    bridge = make_bridge(adapter, None, gate=gate, state=state, bus=bus)
    bridge.runner = sensitive_runner(gate, results)
    async with bridge:
        await bridge.handle(message("clean up"))
        await bridge.wait_idle()
        await bus.wait_idle()
    await bus.close()
    assert results[0].approved
    assert adapter.approvals == []
    assert adapter.closed == []


async def test_stop_resume_mode_and_status_commands(adapter: FakeAdapter, tmp_path) -> None:
    bus, state, gate = await remote_runtime(tmp_path)
    bridge = make_bridge(adapter, Runner(delay=10), gate=gate, state=state, bus=bus)
    await bridge.handle(message("long task"))
    await asyncio.sleep(0.05)
    assert "Working on: long task" in bridge.status()

    assert await bridge.handle(message("/stop", sender=STRANGER)) is Verdict.FORBIDDEN
    assert not state.halted
    assert await bridge.handle(message("/stop")) is Verdict.COMMAND
    await bridge.wait_idle()
    assert state.halted
    assert state.halt_info is not None and state.halt_info.triggered_by == "fake:42"
    assert "Stopped." in adapter.texts()

    assert await bridge.handle(message("another")) is Verdict.IGNORED
    assert "/resume" in adapter.texts()[-1]
    await bridge.handle(message("/resume"))
    assert not state.halted

    await bridge.handle(message("/mode manual"))
    assert state.mode is ExecutionMode.MANUAL
    await bridge.handle(message("/mode nonsense"))
    assert "Mode is manual" in adapter.texts()[-1]
    await bridge.handle(message("/status@omnidesk_bot"))
    assert "Mode: manual" in adapter.texts()[-1]
    await bridge.handle(message("/frobnicate"))
    assert "Unknown command" in adapter.texts()[-1]
    await bus.close()


async def test_runner_failure_is_reported(adapter: FakeAdapter) -> None:
    async def broken(text: str, msg: IncomingMessage) -> str:
        raise RuntimeError("model offline")

    bridge = make_bridge(adapter)
    bridge.runner = broken
    await bridge.handle(message("x"))
    await bridge.wait_idle()
    assert adapter.texts()[-1] == "That failed: RuntimeError: model offline"


def test_callback_parsing_and_text_split() -> None:
    assert parse_callback("perm:abc:y") == ("abc", True)
    assert parse_callback("perm:abc:n") == ("abc", False)
    for bad in (None, "", "perm:abc", "perm:abc:maybe", "other:abc:y"):
        assert parse_callback(bad) is None
    call_id = ToolCall(name="x", risk_tier=RiskTier.SENSITIVE).id
    for row in approval_keyboard(call_id).inline_keyboard:
        for button in row:
            assert len(button.callback_data.encode()) <= 64
    chunks = split_text("a" * 5000 + "\nb")
    assert [len(c) for c in chunks] == [4096, 906]
    assert split_text("x" * 10 + "\n" + "y" * 10, limit=15) == ["x" * 10, "y" * 10]
    assert split_text("") == [" "]


def test_telegram_application_builds_offline() -> None:
    app = TelegramAdapter("123456:TEST-token").build_application()
    handlers = [h for group in app.handlers.values() for h in group]
    assert len(handlers) == 2


class FakeBot:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._next = 100

    async def _record(self, name: str, **kw: Any) -> Any:
        self.calls.append((name, kw))
        self._next += 1
        return SimpleNamespace(message_id=self._next)

    async def send_message(self, **kw: Any) -> Any:
        return await self._record("send_message", **kw)

    async def send_voice(self, **kw: Any) -> Any:
        return await self._record("send_voice", **kw)

    async def send_photo(self, **kw: Any) -> Any:
        return await self._record("send_photo", **kw)

    async def edit_message_text(self, **kw: Any) -> Any:
        return await self._record("edit_message_text", **kw)

    def named(self, name: str) -> list[dict[str, Any]]:
        return [kw for n, kw in self.calls if n == name]


class FakeQuery:
    def __init__(self, data: str, user: str) -> None:
        self.data = data
        self.from_user = SimpleNamespace(id=int(user))
        self.answers: list[str | None] = []

    async def answer(self, text: str | None = None) -> None:
        self.answers.append(text)


class FakeVoice:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.file_size = len(data)
        self.downloads = 0

    async def get_file(self) -> Any:
        async def download_as_bytearray() -> bytearray:
            self.downloads += 1
            return bytearray(self.data)

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)


def update(user: str, *, text: str | None = None, voice: FakeVoice | None = None) -> Any:
    msg = SimpleNamespace(chat_id=int(user), text=text, voice=voice, audio=None)
    return SimpleNamespace(
        effective_message=msg,
        effective_user=SimpleNamespace(id=int(user), username="me", first_name="Me"),
    )


async def telegram_setup(tmp_path, runner=None, **kw: Any):
    bus, state, gate = await remote_runtime(tmp_path)
    bot = FakeBot()
    tg = TelegramAdapter("123:abc", bot=bot)
    bridge = ChannelBridge(
        allowlist=SenderAllowlist({"telegram": [OWNER]}),
        runner=runner or Runner(),
        gate=gate,
        state=state,
        bus=bus,
        **kw,
    )
    bridge.add(tg)
    await bridge.start()
    return bus, gate, bot, tg, bridge


async def test_telegram_approval_buttons_round_trip(tmp_path) -> None:
    bus, gate, bot, tg, bridge = await telegram_setup(tmp_path)
    results: list[Any] = []
    bridge.runner = sensitive_runner(gate, results)

    await tg.on_message(update(OWNER, text="clean up"))
    for _ in range(100):
        if bot.named("send_message"):
            break
        await asyncio.sleep(0.01)
    prompt = bot.named("send_message")[0]
    assert prompt["chat_id"] == OWNER
    assert "shell.run" in prompt["text"]
    approve = prompt["reply_markup"].inline_keyboard[0][0].callback_data

    stranger = FakeQuery(approve, STRANGER)
    await tg.on_callback(SimpleNamespace(callback_query=stranger))
    assert stranger.answers == ["Not allowed."]
    assert not results

    owner = FakeQuery(approve, OWNER)
    await tg.on_callback(SimpleNamespace(callback_query=owner))
    assert owner.answers == ["Approved."]
    await bridge.wait_idle()
    await bus.wait_idle()

    late = FakeQuery(approve, OWNER)
    await tg.on_callback(SimpleNamespace(callback_query=late))
    assert late.answers == ["Already decided or expired."]

    assert results[0].approved and results[0].decided_by == "telegram:42"
    edits = bot.named("edit_message_text")
    assert edits[0]["text"].endswith("Approved by telegram:42.")
    assert bot.named("send_message")[-1]["text"] == "ran it"
    await bridge.stop()
    await bus.close()


async def test_telegram_drops_strangers_without_downloading(tmp_path) -> None:
    runner = Runner()
    bus, _, bot, tg, bridge = await telegram_setup(tmp_path, runner, stt=FakeSTT("hi"))
    voice = FakeVoice(encode_voice_note(tone(), 48_000))
    await tg.on_message(update(STRANGER, voice=voice))
    await tg.on_message(update(STRANGER, text="hello"))
    await bridge.wait_idle()
    assert voice.downloads == 0
    assert runner.goals == []
    assert bot.calls == []
    assert bridge.rejected == 2
    await bridge.stop()
    await bus.close()


async def test_telegram_voice_note_flow(tmp_path) -> None:
    runner = Runner("Done, it's open.")

    async def shot() -> bytes:
        return b"\x89PNG"

    bus, _, bot, tg, bridge = await telegram_setup(
        tmp_path, runner, stt=FakeSTT("open notepad"), tts=FakeTTS(), screenshot=shot
    )
    voice = FakeVoice(encode_voice_note(tone(), 48_000))
    await tg.on_message(update(OWNER, voice=voice))
    await bridge.wait_idle()
    assert voice.downloads == 1
    assert runner.goals == ["open notepad"]
    assert bot.named("send_photo")[0]["photo"] == b"\x89PNG"
    assert bot.named("send_voice")[0]["voice"][:4] == b"OggS"
    texts = [kw["text"] for kw in bot.named("send_message")]
    assert texts == ['Heard: "open notepad"', "Done, it's open."]
    await bridge.stop()
    await bus.close()


async def test_telegram_bad_audio_is_reported(tmp_path) -> None:
    runner = Runner()
    bus, _, bot, tg, bridge = await telegram_setup(tmp_path, runner, stt=FakeSTT("x"))
    await tg.on_message(update(OWNER, voice=FakeVoice(b"not audio")))
    assert runner.goals == []
    assert bot.named("send_message")[0]["text"] == "I couldn't read that audio file."
    await bridge.stop()
    await bus.close()


def ws_bridge(runner: Runner | None = None) -> tuple[CustomWSGateway, ChannelBridge, list]:
    decided: list[tuple[str, bool, str]] = []
    gate = SimpleNamespace(
        pending=[],
        resolve=lambda call_id, approved, by: decided.append((call_id, approved, by)) or True,
    )
    bridge = ChannelBridge(allowlist=SenderAllowlist(), runner=runner or Runner("hi"), gate=gate)
    gateway = CustomWSGateway(WS_TOKEN, port=0)
    bridge.add(gateway)
    asyncio.run(bridge.start())
    return gateway, bridge, decided


def test_ws_gateway_rejects_missing_or_wrong_token_with_403() -> None:
    from fastapi.testclient import TestClient
    from starlette.testclient import WebSocketDenialResponse

    gateway, bridge, _ = ws_bridge()
    client = TestClient(gateway.app)
    for headers, path in (
        ({}, "/ws"),
        ({"Authorization": "Bearer wrong-token-wrong-token"}, "/ws"),
        ({"Authorization": f"Basic {WS_TOKEN}"}, "/ws"),
        ({}, "/ws?token=nope"),
    ):
        with (
            pytest.raises(WebSocketDenialResponse) as info,
            client.websocket_connect(path, headers=headers),
        ):
            pass
        assert info.value.status_code == 403
    assert bridge.rejected == 4
    assert client.get("/health").json() == {"ok": True, "clients": 0}


def test_ws_gateway_message_reply_and_approval() -> None:
    from fastapi.testclient import TestClient

    runner = Runner("Hello from the agent")
    gateway, _, decided = ws_bridge(runner)
    client = TestClient(gateway.app)
    headers = {"Authorization": f"Bearer {WS_TOKEN}"}
    with client.websocket_connect("/ws", headers=headers) as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "message", "text": "say hi"})
        replies = [ws.receive_json(), ws.receive_json()]
        assert {"type": "ack", "verdict": "started"} in replies
        assert {"type": "reply", "text": "Hello from the agent"} in replies
        ws.send_json({"type": "approval", "call_id": "abc", "approved": True})
        assert ws.receive_json() == {"type": "ack", "call_id": "abc", "ok": True}
        ws.send_json({"type": "bogus"})
        assert ws.receive_json()["type"] == "error"
    with client.websocket_connect(f"/ws?token={WS_TOKEN}") as ws:
        assert ws.receive_json()["type"] == "hello"
    assert runner.goals == ["say hi"]
    assert decided == [("abc", True, "ws:token")]


def test_ws_gateway_requires_a_strong_token() -> None:
    with pytest.raises(ValueError):
        CustomWSGateway("short")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_ws_gateway_over_a_real_socket_forwards_events(tmp_path) -> None:
    import websockets
    from websockets.exceptions import InvalidStatus

    async with EventBus() as bus:
        port = free_port()
        gateway = CustomWSGateway(WS_TOKEN, port=port)
        bridge = ChannelBridge(allowlist=SenderAllowlist(), runner=Runner(), bus=bus)
        bridge.add(gateway)
        async with bridge:
            url = f"ws://127.0.0.1:{port}/ws"
            with pytest.raises(InvalidStatus) as info:
                async with websockets.connect(url):
                    pass
            assert info.value.response.status_code == 403
            auth = {"Authorization": f"Bearer {WS_TOKEN}"}
            async with websockets.connect(url, additional_headers=auth) as ws:
                assert '"hello"' in await ws.recv()
                await bus.publish(
                    AgentEvent(
                        type=EventType.VOICE_STATE, source=Layer.CORE, payload={"state": "x"}
                    )
                )
                event = await asyncio.wait_for(ws.recv(), 5)
                assert '"voice_state"' in event


async def test_remote_cli_end_to_end_over_websocket(tmp_path, monkeypatch) -> None:
    import json

    import websockets

    from backend import cli
    from backend.core.settings import Settings
    from backend.l1_io import voice_stack
    from tests.orchestrator_fakes import ScriptedPlanner, call, final

    def no_stt(*a: Any, **k: Any) -> None:
        raise RuntimeError("no speech models in tests")

    monkeypatch.setattr(voice_stack, "build_stt", no_stt)
    monkeypatch.setenv("OMNIDESK_WS_TOKEN", WS_TOKEN)
    port = free_port()
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path / "ws",
        data_dir=tmp_path / "data",
        embedder="hash",
        default_mode=ExecutionMode.AUTO,
        remote_ws_port=port,
        remote_voice_replies=False,
        remote_screenshot_proofs=False,
        reasoning="step",
    )
    planner = ScriptedPlanner(
        call("files_write", path="note.txt", content="hi"),
        call("files_delete", path="note.txt"),
        final("Wrote and deleted note.txt."),
    )
    args = cli.build_parser().parse_args(
        ["remote", "--no-telegram", "--ws", "--no-desktop", "--no-hotkey"]
    )
    server = asyncio.get_running_loop().create_task(cli.cmd_remote(args, settings, planner))
    try:
        auth = {"Authorization": f"Bearer {WS_TOKEN}"}
        for _ in range(200):
            try:
                ws = await websockets.connect(f"ws://127.0.0.1:{port}/ws", additional_headers=auth)
                break
            except OSError:
                assert not server.done(), server.result()
                await asyncio.sleep(0.05)
        async with ws:
            await ws.send(json.dumps({"type": "message", "text": "make and remove a note"}))
            reply = None
            async with asyncio.timeout(20):
                while reply is None:
                    data = json.loads(await ws.recv())
                    if data["type"] == "approval_request":
                        assert data["tool"].endswith("delete")
                        approve = {"type": "approval", "call_id": data["call_id"], "approved": True}
                        await ws.send(json.dumps(approve))
                    elif data["type"] == "reply":
                        reply = data["text"]
        assert reply == "Wrote and deleted note.txt."
        assert not (tmp_path / "ws" / "note.txt").exists()
    finally:
        server.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await server


async def test_app_backend_starts_telegram_only_when_configured(monkeypatch, tmp_path) -> None:
    from pydantic import SecretStr

    from backend import cli
    from backend.core.settings import Settings

    class Vault:
        token: str | None = None

        def get(self, provider: str) -> SecretStr | None:
            assert provider == "telegram"
            return SecretStr(Vault.token) if Vault.token else None

    async def no_voice(settings: Any) -> tuple[None, None]:
        return None, None

    class Server:
        def __init__(self) -> None:
            self.asked: list[str] = []

        async def respond(self, text: str) -> str:
            self.asked.append(text)
            return "done from the app"

    monkeypatch.setattr(cli, "KeyVault", Vault)
    monkeypatch.setattr(cli, "_remote_voice", no_voice)
    rt = SimpleNamespace(gate=None, state=None, bus=None)
    server = Server()

    assert await cli._app_telegram(rt, Settings(_env_file=None, data_dir=tmp_path), server) is None
    Vault.token = "123:abc"
    assert await cli._app_telegram(rt, Settings(_env_file=None, data_dir=tmp_path), server) is None

    settings = Settings(_env_file=None, data_dir=tmp_path, telegram_allowed_users="42, 7")
    bridge = await cli._app_telegram(rt, settings, server)
    assert list(bridge.adapters) == ["telegram"]
    assert bridge.allowlist.members("telegram") == ["42", "7"]
    assert await bridge.runner("open notepad", message()) == "done from the app"
    assert server.asked == ["open notepad"]
