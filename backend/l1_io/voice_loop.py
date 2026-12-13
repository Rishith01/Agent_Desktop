from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np

from backend.core.schemas import AgentEvent, EventType, Layer
from backend.l1_io.audio import FRAME_SECONDS, AudioHub, AudioSink
from backend.l1_io.ducking import Ducker, NullDucker
from backend.l1_io.stt import SpeechToText
from backend.l1_io.tts import TextToSpeech
from backend.l1_io.vad import Segmenter, Utterance, VoiceActivity
from backend.l1_io.wakeword import WakeWordDetector

if TYPE_CHECKING:
    from backend.core.bus import EventBus
    from backend.core.state import AgentState

logger = logging.getLogger(__name__)

Responder = Callable[[str], Awaitable[str]]


class VoiceState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    RECORDING = "recording"
    THINKING = "thinking"
    SPEAKING = "speaking"


@dataclass
class Turn:
    transcript: str = ""
    reply: str = ""
    endpoint_at: float = 0.0
    stt_s: float = 0.0
    respond_s: float = 0.0
    first_audio_at: float | None = None
    interrupted: bool = False
    error: str | None = None

    @property
    def ttfa_s(self) -> float | None:
        if self.first_audio_at is None:
            return None
        return self.first_audio_at - self.endpoint_at


class VoiceAssistant:
    def __init__(
        self,
        *,
        hub: AudioHub,
        vad: VoiceActivity,
        stt: SpeechToText,
        tts: TextToSpeech,
        sink: AudioSink,
        responder: Responder,
        wake: WakeWordDetector | None = None,
        ducker: Ducker | None = None,
        bus: EventBus | None = None,
        state: AgentState | None = None,
        segmenter: Segmenter | None = None,
        follow_up_s: float = 4.0,
        wake_window_s: float = 6.0,
        barge_in_threshold: float = 0.6,
        barge_in_frames: int = 2,
        barge_in_grace_s: float = 0.0,
        session_id: str | None = None,
    ) -> None:
        self.hub = hub
        self.vad = vad
        self.stt = stt
        self.tts = tts
        self.sink = sink
        self.responder = responder
        self.wake = wake
        self.ducker = ducker or NullDucker()
        self.bus = bus
        self.agent_state = state
        self.segmenter = segmenter or Segmenter()
        self.follow_up_s = follow_up_s
        self.wake_window_s = wake_window_s
        self.barge_in_threshold = barge_in_threshold
        self.barge_in_frames = barge_in_frames
        self.barge_in_grace_s = barge_in_grace_s
        self.session_id = session_id
        self.turns: list[Turn] = []
        self.barge_ins: list[float] = []
        self.voice_state = VoiceState.IDLE if wake is not None else VoiceState.LISTENING
        self._deadline: float | None = None
        self._speaking_since = 0.0
        self._barge_run = 0
        self._recent: deque[np.ndarray] = deque(maxlen=max(1, round(0.3 / FRAME_SECONDS)))
        self._turn_task: asyncio.Task[None] | None = None
        self._generation = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        if state is not None:
            state.add_cleanup(self._on_halt_threadsafe)

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        await self._publish_state()
        try:
            async for frame in self.hub.frames():
                await self.handle(frame)
            if self._turn_task is not None:
                await asyncio.wait({self._turn_task})
        finally:
            task = self._turn_task
            if task is not None and not task.done():
                task.cancel()
                await asyncio.wait({task})
            await self.ducker.restore()

    async def handle(self, frame: np.ndarray) -> None:
        now = time.perf_counter()
        probability = self.vad.probability(frame)
        state = self.voice_state

        if state is VoiceState.IDLE:
            if self.wake is not None and self.wake.process(frame):
                await self._listen(self.wake_window_s)
            return

        if state in (VoiceState.LISTENING, VoiceState.RECORDING):
            utterance = self.segmenter.push(frame, probability)
            if utterance is not None:
                await self._set_state(VoiceState.THINKING)
                self._start_turn(utterance, now)
            elif self.segmenter.in_speech and state is VoiceState.LISTENING:
                await self._set_state(VoiceState.RECORDING)
            elif (
                state is VoiceState.LISTENING
                and self._deadline is not None
                and now >= self._deadline
            ):
                await self._expire_listening()
            return

        if state is VoiceState.SPEAKING:
            self._recent.append(frame)
            if now - self._speaking_since < self.barge_in_grace_s:
                return
            self._barge_run = self._barge_run + 1 if probability >= self.barge_in_threshold else 0
            if self._barge_run >= self.barge_in_frames:
                await self._barge_in(now)

    async def _barge_in(self, now: float) -> None:
        dropped = self.sink.flush()
        self.barge_ins.append(time.perf_counter())
        self._generation += 1
        task, self._turn_task = self._turn_task, None
        if task is not None:
            task.cancel()
        self.segmenter.prime(list(self._recent))
        self._recent.clear()
        self._barge_run = 0
        self._deadline = None
        await self._set_state(VoiceState.RECORDING)
        await self._publish(EventType.BARGE_IN, {"dropped_samples": dropped})

    def _start_turn(self, utterance: Utterance, endpoint_at: float) -> None:
        self._generation += 1
        self._turn_task = asyncio.get_running_loop().create_task(
            self._turn(utterance, endpoint_at, self._generation), name="voice-turn"
        )

    async def _turn(self, utterance: Utterance, endpoint_at: float, generation: int) -> None:
        turn = Turn(endpoint_at=endpoint_at)
        self.turns.append(turn)
        try:
            started = time.perf_counter()
            transcript = await self.stt.transcribe(utterance.audio)
            turn.stt_s = time.perf_counter() - started
            turn.transcript = transcript.text.strip()
            if not turn.transcript:
                await self._after_turn(generation)
                return
            await self._publish(EventType.USER_INPUT, {"text": turn.transcript, "via": "voice"})
            started = time.perf_counter()
            turn.reply = (await self.responder(turn.transcript)).strip() or "Done."
            turn.respond_s = time.perf_counter() - started
            if generation != self._generation:
                return
            self._speaking_since = time.perf_counter()
            self._barge_run = 0
            self._recent.clear()
            await self._set_state(VoiceState.SPEAKING)
            async for chunk in self.tts.stream(turn.reply):
                if generation != self._generation:
                    return
                await self.sink.write(chunk.samples, chunk.rate)
                if turn.first_audio_at is None:
                    turn.first_audio_at = time.perf_counter()
            await self.sink.drain()
            if generation != self._generation:
                turn.interrupted = True
                return
            await self._after_turn(generation)
        except asyncio.CancelledError:
            turn.interrupted = True
            raise
        except Exception as exc:
            turn.error = f"{type(exc).__name__}: {exc}"
            logger.exception("voice turn failed")
            await self._after_turn(generation)

    async def _after_turn(self, generation: int) -> None:
        if generation != self._generation:
            return
        self._turn_task = None
        await self._listen(self.follow_up_s)

    async def _listen(self, window_s: float | None) -> None:
        self.segmenter.reset()
        self._deadline = time.perf_counter() + window_s if window_s is not None else None
        await self._set_state(VoiceState.LISTENING)

    async def _expire_listening(self) -> None:
        if self.wake is None:
            self._deadline = None
            await self._set_state(VoiceState.LISTENING)
            return
        self.wake.reset()
        self._deadline = None
        await self._set_state(VoiceState.IDLE)

    async def _set_state(self, state: VoiceState) -> None:
        self.voice_state = state
        quiet = state is VoiceState.IDLE or (
            state is VoiceState.LISTENING and self._deadline is None
        )
        if quiet and self.ducker.ducked:
            await self.ducker.restore()
        elif not quiet and not self.ducker.ducked:
            await self.ducker.duck()
        await self._publish_state()

    async def _publish_state(self) -> None:
        await self._publish(EventType.VOICE_STATE, {"state": self.voice_state.value})

    async def _publish(self, event_type: EventType, payload: dict[str, Any]) -> None:
        if self.bus is None:
            return
        await self.bus.publish(
            AgentEvent(
                type=event_type,
                source=Layer.L1_IO,
                session_id=self.session_id,
                payload=payload,
            )
        )

    def _on_halt_threadsafe(self) -> None:
        self._generation += 1
        self.sink.flush()
        loop = self._loop
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._on_halt)

    def _on_halt(self) -> None:
        self._generation += 1
        task, self._turn_task = self._turn_task, None
        if task is not None:
            task.cancel()
        self.segmenter.reset()
        self._deadline = None
        self.voice_state = VoiceState.IDLE if self.wake is not None else VoiceState.LISTENING
        asyncio.get_running_loop().create_task(self._set_state(self.voice_state))
