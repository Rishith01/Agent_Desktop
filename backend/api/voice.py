from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from backend.api.server import AgentServer


class LocalVoice:
    def __init__(self, task: asyncio.Task[None], parts: Any, sink: Any) -> None:
        self._task = task
        self._parts = parts
        self._sink = sink

    async def stop(self) -> None:
        from backend.l1_io.voice_stack import close_stt

        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._task
        self._sink.close()
        self._parts.close()
        await close_stt(self._parts.stt)


async def start_local_voice(server: AgentServer) -> LocalVoice:
    from backend.l1_io.audio import AudioHub, MicrophoneSource, SoundDeviceSink
    from backend.l1_io.voice_loop import VoiceAssistant
    from backend.l1_io.voice_stack import build_voice, prepare_stt

    rt = server.rt
    settings = rt.settings
    parts = await asyncio.to_thread(build_voice, settings)
    await prepare_stt(parts.stt, warm_local=False)
    hub = AudioHub()
    sink = SoundDeviceSink()
    assistant = VoiceAssistant(
        hub=hub,
        vad=parts.vad,
        stt=parts.stt,
        tts=parts.tts,
        sink=sink,
        responder=server.respond,
        wake=parts.wake,
        ducker=parts.ducker,
        bus=rt.bus,
        state=rt.state,
        follow_up_s=settings.follow_up_s,
        session_id=rt.state.session_id,
    )

    async def run() -> None:
        mic = asyncio.get_running_loop().create_task(MicrophoneSource().run(hub))
        try:
            await assistant.run()
        finally:
            mic.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await mic

    task = asyncio.get_running_loop().create_task(run(), name="ui-voice")
    return LocalVoice(task, parts, sink)
