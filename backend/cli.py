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

logger = logging.getLogger(__name__)

EXIT_CODES = {"completed": 0, "failed": 1, "halted": 2}


def _short(value: Any, limit: int = 140) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class Console:
    def __init__(
        self,
        runtime: Runtime,
        *,
        auto_approve: bool,
        show_thoughts: bool,
        voice: bool = False,
    ) -> None:
        self.rt = runtime
        self.auto_approve = auto_approve
        self.show_thoughts = show_thoughts
        self.voice = voice
        self._in_thought = False
        self._prompt_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()

    def attach(self, *, ask: bool = True) -> None:
        self.rt.bus.subscribe(self.on_event, name="cli.printer")
        if ask:
            self.rt.bus.subscribe(
                self.on_permission, EventType.PERMISSION_REQUESTED, name="cli.ask"
            )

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
        elif not self.voice:
            return
        elif kind is EventType.VOICE_STATE:
            self.write(f"[{p['state']}]")
        elif kind is EventType.USER_INPUT and p.get("via") == "voice":
            self.write(f"you: {p['text']}")
        elif kind is EventType.ASSISTANT_MESSAGE:
            self.write(f"agent: {p['text']}")
        elif kind is EventType.BARGE_IN:
            self.write("   (interrupted)")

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


async def cmd_voice(args: argparse.Namespace, settings: Settings, gateway: Any) -> int:
    from backend.l1_io.audio import AudioHub, MicrophoneSource, SoundDeviceSink
    from backend.l1_io.voice_loop import VoiceAssistant
    from backend.l1_io.voice_stack import VoiceSetupError, build_voice, close_stt, prepare_stt

    print("Loading voice models...")
    try:
        parts = await asyncio.to_thread(build_voice, settings, wake_word=not args.no_wake)
    except VoiceSetupError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    await prepare_stt(parts.stt, warm_local=False)
    print(f"Speech-to-text: {_stt_label(parts.stt)}")
    mode = ExecutionMode(args.mode) if args.mode else None
    async with open_runtime(
        settings,
        gateway=gateway,
        mode=mode,
        desktop=False if args.no_desktop else None,
        headless=not args.headful,
        hotkey=not args.no_hotkey,
    ) as rt:
        console = Console(rt, auto_approve=args.yes, show_thoughts=False, voice=True)
        console.attach()

        async def respond(text: str) -> str:
            result = await rt.orchestrator.run(text)
            if result.status == "completed":
                return result.text
            return f"Sorry, that {result.status}. {result.error or ''}".strip()

        hub = AudioHub()
        sink = SoundDeviceSink()
        assistant = VoiceAssistant(
            hub=hub,
            vad=parts.vad,
            stt=parts.stt,
            tts=parts.tts,
            sink=sink,
            responder=respond,
            wake=parts.wake,
            ducker=parts.ducker,
            bus=rt.bus,
            state=rt.state,
            follow_up_s=settings.follow_up_s,
            session_id=rt.state.session_id,
        )
        wake = settings.wake_word.replace("_", " ")
        console.write(
            f"Voice ready. Say '{wake}' and then your request." if parts.wake else "Listening."
        )
        console.write("Speak over the reply to interrupt it. Ctrl+Alt+Esc stops everything.")
        mic = asyncio.get_running_loop().create_task(MicrophoneSource().run(hub))
        try:
            await assistant.run()
        finally:
            mic.cancel()
            sink.close()
            parts.close()
            await close_stt(parts.stt)
    return 0


async def cmd_models(args: argparse.Namespace, settings: Settings, completion: Any = None) -> int:
    import time

    from backend.l3_reasoning.gateway import brief_error, load_routes

    routes = load_routes(settings.models_config)
    roles = list(routes) if args.all else ["planner"]
    vault = KeyVault()
    if completion is None:
        import litellm

        completion = litellm.acompletion
    seen: set[str] = set()
    working = 0
    for role in roles:
        print(f"\n{role}:")
        for route in routes.get(role, []):
            label = f"  {route.name:<24}"
            key = vault.get(route.provider) if route.needs_key else None
            if route.needs_key and key is None:
                print(f"{label} skipped - no {route.provider} key")
                continue
            if route.name in seen:
                print(f"{label} (checked above)")
                continue
            seen.add(route.name)
            options: dict[str, Any] = {
                "model": route.model,
                "messages": [{"role": "user", "content": "Reply with the word OK."}],
                "timeout": min(route.timeout_s, args.timeout),
                "max_tokens": 200,
            }
            if key is not None:
                options["api_key"] = key.get_secret_value()
            if route.api_base:
                options["api_base"] = route.api_base
            started = time.perf_counter()
            try:
                await asyncio.wait_for(completion(**options), args.timeout + 5)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                reason = brief_error(route.name, exc, status).removesuffix(
                    " Trying the next model."
                )
                print(f"{label} FAILED  {reason.split(': ', 1)[-1]}")
                continue
            working += 1
            print(f"{label} ok      {time.perf_counter() - started:.1f} s")
    if working == 0:
        print("\nNo model answered. Check your keys in .env and your internet connection.")
        return 1
    print(f"\n{working} model(s) working.")
    return 0


async def cmd_serve(args: argparse.Namespace, settings: Settings, gateway: Any) -> int:
    import uvicorn

    from backend.api.server import AgentServer, capture_screen
    from backend.api.voice import start_local_voice

    mode = ExecutionMode(args.mode) if args.mode else None
    async with open_runtime(
        settings,
        gateway=gateway,
        mode=mode,
        desktop=False if args.no_desktop else None,
        headless=not args.headful,
        hotkey=not args.no_hotkey,
        session_title="app",
    ) as rt:
        server = AgentServer(
            rt,
            voice_factory=start_local_voice,
            screen=capture_screen,
            dictation=_app_dictation(settings),
        )
        config = uvicorn.Config(
            server.app, host=settings.api_host, port=settings.api_port, log_level="warning"
        )
        web = uvicorn.Server(config)
        bridge = None if args.no_telegram else await _app_telegram(rt, settings, server)
        async with server:
            print(f"OmniDesk backend on http://{settings.api_host}:{settings.api_port}")
            print("Open the OmniDesk app, or stop with Ctrl+C.")
            try:
                if bridge is not None:
                    await bridge.start()
                    print("Telegram remote control is on.")
                await web.serve()
            finally:
                if bridge is not None:
                    await bridge.stop()
                    if bridge.stt is not None:
                        from backend.l1_io.voice_stack import close_stt

                        await close_stt(bridge.stt)
    return 0


def _app_dictation(settings: Settings) -> Any:
    from backend.api.dictation import MicDictation
    from backend.l1_io.audio import MicrophoneSource
    from backend.l1_io.voice_stack import build_stt, prepare_stt

    async def stt() -> Any:
        engine = await asyncio.to_thread(build_stt, settings, dictation=True)
        await prepare_stt(engine)
        return engine

    return MicDictation(source_factory=MicrophoneSource, stt_factory=stt)


async def _app_telegram(rt: Runtime, settings: Settings, server: Any) -> Any:
    from backend.l1_io.channels import ChannelBridge, SenderAllowlist
    from backend.l1_io.telegram_adapter import TelegramAdapter

    token = KeyVault().get("telegram")
    if token is None or not settings.telegram_allowlist:
        return None
    stt, tts = await _remote_voice(settings)

    async def run_task(text: str, msg: Any) -> str:
        return await server.respond(text)

    bridge = ChannelBridge(
        allowlist=SenderAllowlist({"telegram": settings.telegram_allowlist}),
        runner=run_task,
        gate=rt.gate,
        state=rt.state,
        bus=rt.bus,
        stt=stt,
        tts=tts,
        screenshot=_screenshot_proof if settings.remote_screenshot_proofs else None,
    )
    bridge.add(TelegramAdapter(token.get_secret_value()))
    return bridge


async def cmd_remote(args: argparse.Namespace, settings: Settings, gateway: Any) -> int:
    from backend.l1_io.channels import ChannelBridge, SenderAllowlist

    vault = KeyVault()
    telegram_token = None if args.no_telegram else vault.get("telegram")
    if not args.no_telegram and telegram_token is None:
        print(
            "No Telegram bot token. Create a bot with @BotFather, then run\n"
            "  python -m backend.cli key set telegram\n"
            "or start with --no-telegram --ws to use only the WebSocket gateway.",
            file=sys.stderr,
        )
        return 1
    if telegram_token is not None and not settings.telegram_allowlist:
        print(
            "OMNIDESK_TELEGRAM_ALLOWED_USERS is empty, so every Telegram message will be dropped.\n"
            "Message the bot once; the console shows your user id to add to .env.",
            file=sys.stderr,
        )
    if telegram_token is None and not args.ws:
        print("Nothing to start: enable Telegram or pass --ws.", file=sys.stderr)
        return 1

    stt, tts = await _remote_voice(settings)
    mode = ExecutionMode(args.mode) if args.mode else None
    async with open_runtime(
        settings,
        gateway=gateway,
        mode=mode,
        desktop=False if args.no_desktop else None,
        headless=not args.headful,
        hotkey=not args.no_hotkey,
        session_title="remote",
    ) as rt:
        console = Console(rt, auto_approve=False, show_thoughts=False, voice=True)
        console.attach(ask=False)

        async def run_task(text: str, msg: Any) -> str:
            console.write(f"{msg.channel} {msg.sender_name or msg.sender_id}: {text}")
            result = await rt.orchestrator.run(text)
            if result.status == "completed":
                return result.text
            return f"That {result.status}. {result.error or ''}".strip()

        bridge = ChannelBridge(
            allowlist=SenderAllowlist({"telegram": settings.telegram_allowlist}),
            runner=run_task,
            gate=rt.gate,
            state=rt.state,
            bus=rt.bus,
            stt=stt,
            tts=tts,
            screenshot=_screenshot_proof if settings.remote_screenshot_proofs else None,
        )
        if telegram_token is not None:
            from backend.l1_io.telegram_adapter import TelegramAdapter

            bridge.add(TelegramAdapter(telegram_token.get_secret_value()))
        if args.ws:
            from backend.l1_io.ws_gateway import CustomWSGateway

            token = _ws_token(vault)
            bridge.add(
                CustomWSGateway(token, host=settings.remote_ws_host, port=settings.remote_ws_port)
            )
            console.write(
                f"WebSocket gateway: ws://{settings.remote_ws_host}:{settings.remote_ws_port}/ws "
                "(send 'Authorization: Bearer <token>')"
            )
        try:
            async with bridge:
                console.write(f"Remote control on: {', '.join(bridge.adapters)}. Ctrl+C to quit.")
                await asyncio.Event().wait()
        finally:
            if stt is not None:
                from backend.l1_io.voice_stack import close_stt

                await close_stt(stt)
    return 0


async def _remote_voice(settings: Settings) -> tuple[Any, Any]:
    from backend.l1_io.voice_stack import build_stt

    try:
        stt = await asyncio.to_thread(build_stt, settings)
    except Exception as exc:
        logger.warning("voice notes disabled: %s", exc)
        stt = None
    tts = None
    if settings.remote_voice_replies:
        from backend.l1_io.models import VoicePaths
        from backend.l1_io.voice_stack import build_tts

        try:
            tts = await asyncio.to_thread(build_tts, settings, VoicePaths(settings.models_dir))
        except Exception as exc:
            logger.warning("spoken replies disabled (run voice-setup to enable): %s", exc)
    return stt, tts


async def _screenshot_proof() -> bytes | None:
    from backend.l2_perception.screen_capture import ScreenCapture

    frame = await ScreenCapture().agrab()
    return await asyncio.to_thread(frame.to_png, 1280)


def _ws_token(vault: Any) -> str:
    import secrets

    existing = vault.get("omnidesk-ws")
    if existing is not None:
        return existing.get_secret_value()
    token = secrets.token_urlsafe(32)
    try:
        vault.set("omnidesk-ws", token)
        print(f"New WebSocket token (saved to the keyring): {token}")
    except Exception:
        print(f"New WebSocket token for this session only (keyring unavailable): {token}")
    return token


def _stt_label(stt: Any) -> str:
    cloud = getattr(stt, "cloud", None)
    if cloud is None:
        return "local Whisper only (add a Groq key for better accuracy)"
    return f"Groq {cloud.model}, falling back to local Whisper"


async def cmd_dictate(args: argparse.Namespace, settings: Settings) -> int:
    if sys.platform != "win32":
        print("dictation needs Windows", file=sys.stderr)
        return 1
    from backend.l1_io.audio import AudioHub, MicrophoneSource
    from backend.l1_io.dictation import ClipboardPaster, PushToTalk, SmartDictation, parse_combo
    from backend.l1_io.voice_stack import build_stt, close_stt, prepare_stt

    print("Loading speech-to-text...")
    stt = await asyncio.to_thread(build_stt, settings, dictation=True)
    await prepare_stt(stt)
    print(f"Speech-to-text: {_stt_label(stt)}")
    hub = AudioHub(preroll_s=0.5)
    dictation = SmartDictation(hub=hub, stt=stt, paster=ClipboardPaster())
    loop = asyncio.get_running_loop()
    lock = asyncio.Lock()
    tasks: set[asyncio.Task[None]] = set()

    async def begin() -> None:
        async with lock:
            await dictation.start()

    async def finish() -> None:
        async with lock:
            result = await dictation.stop()
        if result is not None:
            print(f"[{result.app or 'app'}] {result.text}")

    def schedule(fn: Any) -> None:
        task = loop.create_task(fn())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    combo = parse_combo(args.hotkey or settings.dictation_hotkey)
    ptt = PushToTalk(combo, on_press=lambda: schedule(begin), on_release=lambda: schedule(finish))
    mic = loop.create_task(MicrophoneSource().run(hub))
    ptt.start(loop)
    print(f"Hold {'+'.join(sorted(combo))} and speak; release to paste. Ctrl+C to quit.")
    try:
        await mic
    finally:
        ptt.stop()
        await close_stt(stt)
    return 0


def cmd_voice_setup(args: argparse.Namespace, settings: Settings) -> int:
    from backend.l1_io.models import VoicePaths, ensure_models
    from backend.l1_io.stt import FasterWhisperSTT

    paths = VoicePaths(settings.models_dir)
    shown: dict[str, int] = {}

    def progress(name: str, done: int, total: int | None) -> None:
        step = int(done * 10 / total) if total else done // (50 << 20)
        if shown.get(name) != step:
            shown[name] = step
            size = f"{done / 1e6:.0f}/{total / 1e6:.0f} MB" if total else f"{done / 1e6:.0f} MB"
            print(f"  {name}: {size}")

    print(f"Voice models folder: {paths.root}")
    fetched = ensure_models(
        paths, piper_voice=None if args.no_piper else settings.piper_voice, progress=progress
    )
    print(f"Downloaded {len(fetched)} file(s); others were already present.")
    print(f"Fetching Whisper '{settings.whisper_model}' (first time only)...")
    FasterWhisperSTT(settings.whisper_model, download_root=paths.whisper).close()
    print("Voice is ready. Try: python -m backend.cli voice")
    return 0


async def cmd_voice_bench(args: argparse.Namespace, settings: Settings) -> int:
    import os
    import platform
    import statistics
    import time

    import numpy as np

    from backend.l1_io.audio import SAMPLE_RATE, resample
    from backend.l1_io.models import VoicePaths
    from backend.l1_io.stt import FasterWhisperSTT
    from backend.l1_io.tts import KokoroTTS

    paths = VoicePaths(settings.models_dir)
    if not paths.kokoro_model.exists():
        print("run `python -m backend.cli voice-setup` first", file=sys.stderr)
        return 1
    print(f"CPU: {platform.processor() or platform.machine()} | logical cores: {os.cpu_count()}")
    tts = KokoroTTS(paths.kokoro_model, paths.kokoro_voices, voice=settings.tts_voice)
    tts.warm()
    hotwords = settings.whisper_vocabulary.strip() or None

    def timed(fn: Any, runs: int = 3) -> float:
        samples = []
        for _ in range(runs):
            start = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - start)
        return statistics.median(samples)

    first = timed(lambda: tts._synth("Sure,"))
    print(f"Kokoro first chunk ('Sure,'): {first * 1000:.0f} ms")
    if args.mic:
        import sounddevice as sd

        print(f"Recording {args.mic:g} s from your microphone. Speak now...")
        recorded = sd.rec(int(args.mic * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
        sd.wait()
        clip = recorded[:, 0].astype(np.float32)
        print("Recorded. Transcribing with each model...")
    else:
        speech, rate = tts._synth("Create a note called groceries and remind me tomorrow.")
        clip = resample(speech, rate, SAMPLE_RATE)
    print(f"Test clip: {len(clip) / SAMPLE_RATE:.1f} s of audio")
    await _bench_cloud(settings, clip, first)
    best: tuple[float, str, int] | None = None
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        for threads in [int(t) for t in args.threads.split(",") if t.strip()]:
            stt = FasterWhisperSTT(
                model,
                download_root=paths.whisper,
                language="en",
                cpu_threads=threads,
                beam_size=args.beam,
                hotwords=hotwords,
            )
            stt._transcribe_sync(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
            text = stt._transcribe_sync(clip).text
            cost = timed(lambda s=stt: s._transcribe_sync(clip))
            stt.close()
            fits = cost + first < 1.2
            label = "auto" if threads == 0 else str(threads)
            print(
                f"Whisper {model:<9} threads={label:<4} {cost * 1000:6.0f} ms  "
                f"[{'ok' if fits else 'too slow'}]  heard: {text!r}"
            )
            if fits and (
                best is None or (_model_rank(model), -cost) > (_model_rank(best[1]), -best[0])
            ):
                best = (cost, model, threads)
    tts.close()
    if best is None:
        print("Nothing fits 1.2 s; use the fastest line above and expect a slower reply.")
    else:
        print("Best fit (largest model that fits 1.2 s), put in your .env:")
        print(f"  OMNIDESK_WHISPER_MODEL={best[1]}")
        print(f"  OMNIDESK_WHISPER_THREADS={best[2]}")
        print("  OMNIDESK_WHISPER_LANGUAGE=en")
    return 0


async def _bench_cloud(settings: Settings, clip: Any, first: float) -> None:
    import statistics
    import time

    from backend.l1_io.stt import CloudSTTError, GroqSTT
    from backend.l3_reasoning.key_vault import KeyVault

    key = KeyVault().get("groq")
    if key is None:
        print("Groq cloud: skipped (no key; add one with `python -m backend.cli key set groq`)")
        return
    cloud = GroqSTT(key.get_secret_value(), model=settings.cloud_stt_model, language="en")
    try:
        await cloud.warm()
        times = []
        text = ""
        for _ in range(3):
            start = time.perf_counter()
            text = (await cloud.transcribe(clip)).text
            times.append(time.perf_counter() - start)
        cost = statistics.median(times)
        fits = "ok" if cost + first < 1.2 else "over 1.2 s"
        print(
            f"Groq {settings.cloud_stt_model:<22} {cost * 1000:6.0f} ms  "
            f"(best {min(times) * 1000:.0f}, worst {max(times) * 1000:.0f})  [{fits}]  "
            f"heard: {text!r}"
        )
    except CloudSTTError as exc:
        print(f"Groq cloud: failed ({exc})")
    finally:
        await cloud.aclose()


def _model_rank(model: str) -> int:
    order = ["tiny", "base", "small", "medium", "large"]
    family = model.split(".")[0].split("-")[0]
    return order.index(family) if family in order else -1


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

    voice = sub.add_parser("voice", help="talk to the agent (wake word, barge-in, follow-ups)")
    voice.add_argument("--no-wake", action="store_true", help="listen without a wake word")
    agent_flags(voice)
    dictate = sub.add_parser("dictate", help="push-to-talk dictation into any app (Windows)")
    dictate.add_argument("--hotkey", help="e.g. ctrl+alt+space (default from settings)")
    models = sub.add_parser("models", help="check which AI models in config/models.toml answer")
    models.add_argument("--all", action="store_true", help="check every role, not just the planner")
    models.add_argument("--timeout", type=float, default=20.0, help="seconds to wait per model")
    serve = sub.add_parser("serve", help="run the backend for the desktop app")
    serve.add_argument(
        "--no-telegram", action="store_true", help="do not start the Telegram bot with the app"
    )
    agent_flags(serve)
    remote = sub.add_parser("remote", help="control the agent from Telegram or a WebSocket client")
    remote.add_argument("--no-telegram", action="store_true", help="do not start the Telegram bot")
    remote.add_argument("--ws", action="store_true", help="start the WebSocket gateway")
    agent_flags(remote)
    bench = sub.add_parser("voice-bench", help="time Whisper and Kokoro on this PC")
    bench.add_argument("--models", default="tiny.en,base.en")
    bench.add_argument("--threads", default="0,2,4,6", help="CPU thread counts to try")
    bench.add_argument(
        "--mic",
        type=float,
        default=0,
        metavar="SECONDS",
        help="record your own voice instead of a synthetic clip",
    )
    bench.add_argument("--beam", type=int, default=1, help="beam size (5 = more accurate)")
    setup = sub.add_parser("voice-setup", help="download the voice models")
    setup.add_argument("--no-piper", action="store_true", help="skip the Piper fallback voice")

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
    if args.command == "voice":
        return await cmd_voice(args, settings, gateway)
    if args.command == "dictate":
        return await cmd_dictate(args, settings)
    if args.command == "voice-setup":
        return cmd_voice_setup(args, settings)
    if args.command == "voice-bench":
        return await cmd_voice_bench(args, settings)
    if args.command == "models":
        return await cmd_models(args, settings)
    if args.command == "serve":
        return await cmd_serve(args, settings, gateway)
    if args.command == "remote":
        return await cmd_remote(args, settings, gateway)
    return cmd_key(args)


def main(argv: Sequence[str] | None = None, *, gateway: Any = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    agent_command = args.command in {
        "run",
        "resume",
        "record",
        "voice",
        "dictate",
        "voice-bench",
        "voice-setup",
        "serve",
        "remote",
    }
    level = logging.WARNING if agent_command else settings.log_level.upper()
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    try:
        return asyncio.run(_dispatch(args, settings, gateway))
    except KeyboardInterrupt:
        hint = (
            " Resume later with: python -m backend.cli resume"
            if args.command in {"run", "resume", "voice"}
            else ""
        )
        print(f"\nStopped.{hint}", file=sys.stderr)
        return 130


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(".env", override=False)
    sys.exit(main())
