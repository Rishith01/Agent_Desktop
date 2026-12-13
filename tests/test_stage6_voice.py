import asyncio
import os
import sys
import warnings

import numpy as np
import pytest

from backend.core.bus import EventBus
from backend.core.schemas import AgentEvent, EventType
from backend.core.settings import Settings
from backend.core.state import AgentState
from backend.l1_io.audio import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioHub,
    MemorySink,
    WavSource,
    frames_of,
    read_wav,
    resample,
    write_wav,
)
from backend.l1_io.ducking import PycawDucker
from backend.l1_io.tts import FallbackTTS, clean_for_speech, split_for_speech
from backend.l1_io.vad import EnergyVAD, Segmenter
from backend.l1_io.voice_loop import VoiceAssistant, VoiceState
from tests.voice_fakes import (
    FailingTTS,
    FakeDucker,
    FakeSTT,
    FakeTTS,
    FakeWake,
    frame_aligned,
    real_models,
    silence,
    speech_like,
    whisper_available,
)

TTFA_BUDGET_S = 1.2
BARGE_IN_BUDGET_S = 0.100


def test_segmenter_endpoints_with_preroll_and_ignores_blips():
    seg = Segmenter(silence_s=0.3, min_speech_s=0.1, preroll_s=0.2)
    vad = EnergyVAD()
    audio = np.concatenate(
        [silence(0.5), speech_like(0.02), silence(0.5), speech_like(0.8), silence(0.6)]
    )
    utterances = [u for f in frames_of(audio) if (u := seg.push(f, vad.probability(f)))]
    assert len(utterances) == 1
    utterance = utterances[0]
    assert 0.8 <= utterance.duration_s <= 0.8 + 0.2 + 0.3 + 0.1
    assert utterance.speech_s >= 0.7


def test_segmenter_max_length_and_prime():
    seg = Segmenter(max_s=1.0)
    vad = EnergyVAD()
    out = [u for f in frames_of(speech_like(2.5)) if (u := seg.push(f, vad.probability(f)))]
    assert len(out) == 2 and all(u.duration_s <= 1.05 for u in out)
    seg.prime(frames_of(speech_like(0.2)))
    assert seg.in_speech


async def test_hub_fans_out_and_keeps_preroll():
    hub = AudioHub(preroll_s=0.1)
    got_a, got_b = [], []

    async def reader(store):
        async for frame in hub.frames():
            store.append(frame)

    tasks = [asyncio.create_task(reader(got_a)), asyncio.create_task(reader(got_b))]
    await asyncio.sleep(0)
    source = WavSource(speech_like(0.5), SAMPLE_RATE, realtime=False)
    await source.run(hub)
    await asyncio.gather(*tasks)
    assert len(got_a) == len(got_b) == len(source.frames)
    assert len(hub.preroll()) == round(0.1 * SAMPLE_RATE / FRAME_SAMPLES)


def test_wav_round_trip_and_resample(tmp_path):
    path = tmp_path / "clip.wav"
    write_wav(path, speech_like(0.5), 22_050)
    samples, rate = read_wav(path)
    assert rate == 22_050 and len(samples) == 8_000
    assert len(resample(samples, 22_050, 16_000)) == pytest.approx(5_805, abs=2)


def test_speech_text_chunking():
    text = (
        "**Sure**, I created [notes.txt](file:///x) in your workspace and wrote the text you "
        "asked for into it, then checked it twice. Anything else?"
    )
    chunks = split_for_speech(text)
    assert chunks[0] == "Sure,"
    assert split_for_speech("I created the groceries note for you today")[0] == (
        "I created the groceries note"
    )
    assert split_for_speech("Done.") == ["Done."]
    assert " ".join(chunks).split() == clean_for_speech(text).split()
    assert "notes.txt" in " ".join(chunks) and "*" not in " ".join(chunks)
    assert all(len(c) <= 220 for c in chunks)
    assert split_for_speech("   ") == []


async def test_fallback_tts():
    fallback = FakeTTS(delay_s=0)
    tts = FallbackTTS(FailingTTS(after=0), fallback)
    chunks = [c async for c in tts.stream("hello there")]
    assert tts.used_fallback and len(chunks) == 2
    mid = FallbackTTS(FailingTTS(after=1), FakeTTS(delay_s=0))
    chunks = [c async for c in mid.stream("hello there")]
    assert len(chunks) == 1 and not mid.used_fallback


class FakeVolume:
    def __init__(self, level):
        self.level = level

    def GetMasterVolume(self):
        return self.level

    def SetMasterVolume(self, level, _ctx):
        self.level = level


class FakeSession:
    def __init__(self, pid, level):
        self.ProcessId = pid
        self.SimpleAudioVolume = FakeVolume(level)


async def test_pycaw_ducker_lowers_others_and_restores():
    sessions = [FakeSession(10, 0.8), FakeSession(42, 1.0), FakeSession(0, 1.0), FakeSession(11, 0)]
    ducker = PycawDucker(factor=0.25, sessions=lambda: sessions, own_pid=42)
    await ducker.duck()
    assert [s.SimpleAudioVolume.level for s in sessions] == [0.2, 1.0, 1.0, 0]
    await ducker.duck()
    assert sessions[0].SimpleAudioVolume.level == 0.2
    await ducker.restore()
    assert [s.SimpleAudioVolume.level for s in sessions] == [0.8, 1.0, 1.0, 0]
    assert not ducker.ducked
    with pytest.raises(ValueError):
        PycawDucker(factor=2)


def make_assistant(hub, *, stt=None, tts=None, sink=None, wake=None, **kwargs):
    return VoiceAssistant(
        hub=hub,
        vad=kwargs.pop("vad", EnergyVAD()),
        stt=stt or FakeSTT(),
        tts=tts or FakeTTS(),
        sink=sink or MemorySink(),
        responder=kwargs.pop("responder", None) or _echo,
        wake=wake,
        segmenter=kwargs.pop("segmenter", None) or Segmenter(silence_s=0.3),
        **kwargs,
    )


async def _echo(text: str) -> str:
    return f"You said {text}"


async def run_with(source, assistant, hub, timeout_s=30):
    runner = asyncio.create_task(assistant.run())
    await asyncio.sleep(0)
    await source.run(hub)
    await asyncio.wait_for(runner, timeout_s)


async def test_prerecorded_wav_pipeline_ttfa(tmp_path):
    clip = tmp_path / "request.wav"
    write_wav(clip, np.concatenate([silence(0.4), speech_like(1.0), silence(1.4)]), 16_000)
    hub = AudioHub()
    sink = MemorySink()
    stt = FakeSTT(["open notepad"], delay_s=0.15)
    tts = FakeTTS(delay_s=0.1, chunk_s=0.2)
    async with EventBus() as bus:
        events: list[AgentEvent] = []
        bus.subscribe(events.append)
        assistant = make_assistant(hub, stt=stt, tts=tts, sink=sink, bus=bus, follow_up_s=10)
        await run_with(WavSource.from_file(clip), assistant, hub)
        await bus.wait_idle()

    [turn] = assistant.turns
    assert turn.transcript == "open notepad"
    assert turn.reply == "You said open notepad"
    assert turn.ttfa_s is not None and turn.ttfa_s < TTFA_BUDGET_S, turn.ttfa_s
    print(f"\nwav pipeline TTFA {turn.ttfa_s * 1000:.0f} ms")
    assert 1.0 <= stt.heard[0] <= 1.7
    assert tts.spoken == ["You said open notepad"]
    assert len(sink.chunks) == 4
    states = [e.payload["state"] for e in events if e.type is EventType.VOICE_STATE]
    assert states[:5] == ["listening", "recording", "thinking", "speaking", "listening"]
    voice_inputs = [e for e in events if e.type is EventType.USER_INPUT]
    assert voice_inputs[0].payload == {"text": "open notepad", "via": "voice"}


async def test_barge_in_flushes_tts_within_100ms():
    onset = frame_aligned(3.0)
    audio = np.concatenate(
        [silence(0.3), speech_like(0.7), silence(onset - 1.0), speech_like(0.8), silence(0.9)]
    )
    hub = AudioHub()
    sink = MemorySink()
    tts = FakeTTS(delay_s=0.02, chunk_s=1.0)
    stt = FakeSTT(["tell me a long story", "stop, open my email instead"], delay_s=0.05)
    replies = iter(["Once upon a time there was a very long story indeed", "Opening email"])

    async def respond(text):
        return next(replies)

    async with EventBus() as bus:
        barges: list[AgentEvent] = []
        bus.subscribe(barges.append, EventType.BARGE_IN)
        assistant = make_assistant(
            hub, stt=stt, tts=tts, sink=sink, responder=respond, bus=bus, follow_up_s=10
        )
        source = WavSource(audio, SAMPLE_RATE)
        await run_with(source, assistant, hub)
        await bus.wait_idle()

    assert len(sink.flushes) == 1
    flushed_at, dropped = sink.flushes[0]
    first_speech_frame = round(onset * SAMPLE_RATE) // FRAME_SAMPLES
    latency = flushed_at - source.emitted_at[first_speech_frame]
    print(f"\nbarge-in {latency * 1000:.1f} ms")
    assert 0 <= latency < BARGE_IN_BUDGET_S, f"barge-in took {latency * 1000:.1f} ms"
    assert dropped > 0 and barges[0].payload["dropped_samples"] == dropped
    first, second = assistant.turns
    assert first.interrupted and second.transcript == "stop, open my email instead"
    assert second.reply == "Opening email"
    writes_after_flush = [t for t, _ in sink.chunks if flushed_at < t < second.endpoint_at]
    assert writes_after_flush == []
    assert stt.heard[1] >= 0.7


async def test_wake_word_window_and_follow_up():
    seq = np.concatenate(
        [
            silence(0.5),
            speech_like(0.6),
            silence(1.0),
            speech_like(0.6),
            silence(2.4),
            speech_like(0.6),
            silence(0.8),
        ]
    )
    hub = AudioHub()
    wake = FakeWake(fire_on={5})
    ducker = FakeDucker()
    stt = FakeSTT(["first", "second", "third"], delay_s=0.01)
    assistant = make_assistant(
        hub,
        stt=stt,
        tts=FakeTTS(delay_s=0.01, chunk_s=0.05),
        wake=wake,
        ducker=ducker,
        follow_up_s=1.0,
        wake_window_s=3.0,
    )
    assert assistant.voice_state is VoiceState.IDLE
    await run_with(WavSource(seq, SAMPLE_RATE), assistant, hub)
    assert [t.transcript for t in assistant.turns] == ["first", "second"]
    assert assistant.voice_state is VoiceState.IDLE
    assert ducker.log[0] == "duck" and ducker.log[-1] == "restore"


async def test_wake_window_expires_without_speech():
    hub = AudioHub()
    wake = FakeWake(fire_on={3})
    assistant = make_assistant(hub, wake=wake, wake_window_s=0.3)
    await run_with(WavSource(silence(1.0), SAMPLE_RATE), assistant, hub)
    assert assistant.turns == [] and assistant.voice_state is VoiceState.IDLE
    assert wake.resets >= 1


async def test_halt_silences_speech_immediately(tmp_path):
    hub = AudioHub()
    sink = MemorySink()
    state = AgentState(workspace_root=tmp_path)
    tts = FakeTTS(delay_s=0.02, chunk_s=1.0)
    assistant = make_assistant(hub, tts=tts, sink=sink, state=state, follow_up_s=10)
    audio = np.concatenate([silence(0.2), speech_like(0.6), silence(2.5)])
    runner = asyncio.create_task(assistant.run())
    feeder = asyncio.create_task(WavSource(audio, SAMPLE_RATE).run(hub))
    while assistant.voice_state is not VoiceState.SPEAKING:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.1)
    state.halt("hotkey", triggered_by="test")
    await asyncio.sleep(0.05)
    assert sink.flushes and not sink.playing
    assert assistant.voice_state is VoiceState.LISTENING
    written = tts.chunks_out
    await feeder
    await asyncio.wait_for(runner, 5)
    assert tts.chunks_out == written
    assert assistant.turns[0].interrupted


async def test_empty_transcript_returns_to_listening():
    hub = AudioHub()
    tts = FakeTTS()
    assistant = make_assistant(hub, stt=FakeSTT([""]), tts=tts, follow_up_s=10)
    audio = np.concatenate([silence(0.2), speech_like(0.5), silence(0.8)])
    await run_with(WavSource(audio, SAMPLE_RATE), assistant, hub)
    assert tts.spoken == [] and assistant.voice_state is VoiceState.LISTENING


real = real_models()
needs_models = pytest.mark.skipif(real is None, reason="voice models not downloaded")


@pytest.fixture(scope="module")
def kokoro():
    from backend.l1_io.tts import KokoroTTS

    tts = KokoroTTS(real.kokoro_model, real.kokoro_voices, voice="am_adam")
    tts.warm()
    yield tts
    tts.close()


async def kokoro_speech(tts, text: str) -> np.ndarray:
    parts = [resample(c.samples, c.rate, SAMPLE_RATE) async for c in tts.stream(text)]
    return np.concatenate(parts)


@needs_models
async def test_real_models_wav_pipeline_ttfa(tmp_path, kokoro):
    from backend.l1_io.vad import SileroVAD

    request = await kokoro_speech(kokoro, "Create a note called groceries.")
    clip = tmp_path / "spoken.wav"
    write_wav(clip, np.concatenate([silence(0.4), request, silence(1.5)]), SAMPLE_RATE)
    model = Settings(_env_file=None).whisper_model
    if whisper_available(real, model):
        from backend.l1_io.stt import FasterWhisperSTT, warm

        stt = FasterWhisperSTT(model, download_root=real.whisper, language="en")
        warm(stt)
    else:
        stt = FakeSTT(["Create a note called groceries."], delay_s=0.0)

    async def respond(text):
        return "Sure, I created the groceries note for you."

    hub = AudioHub()
    sink = MemorySink()
    assistant = make_assistant(
        hub,
        vad=SileroVAD(real.silero),
        segmenter=Segmenter(silence_s=0.4),
        stt=stt,
        tts=kokoro,
        sink=sink,
        responder=respond,
        follow_up_s=10,
    )
    await run_with(WavSource.from_file(clip), assistant, hub, timeout_s=60)
    [turn] = assistant.turns
    assert turn.error is None, f"voice turn failed: {turn.error}"
    assert "grocer" in turn.transcript.lower(), f"transcript was {turn.transcript!r}"
    assert turn.first_audio_at is not None, (
        f"no audio produced; reply={turn.reply!r} chunks={len(sink.chunks)}"
    )
    report = (
        f"real-model TTFA {turn.ttfa_s * 1000:.0f} ms "
        f"(speech-to-text {turn.stt_s * 1000:.0f} ms) on this machine"
    )
    print(f"\n{report}")
    if turn.ttfa_s >= TTFA_BUDGET_S:
        if os.environ.get("OMNIDESK_ENFORCE_TTFA") == "1":
            pytest.fail(f"{report}, budget {TTFA_BUDGET_S}s")
        warnings.warn(
            f"{report} exceeds {TTFA_BUDGET_S}s; run `python -m backend.cli voice-bench` "
            "to pick a faster Whisper model",
            stacklevel=1,
        )


@needs_models
async def test_real_silero_barge_in_on_synthetic_speech(kokoro):
    from backend.l1_io.vad import SileroVAD

    request = await kokoro_speech(kokoro, "Tell me about the weather.")
    interrupt = await kokoro_speech(kokoro, "Stop, that's enough.")
    onset = frame_aligned(len(request) / SAMPLE_RATE + 2.5)
    lead = silence(0.3)
    gap = silence(onset - 0.3 - len(request) / SAMPLE_RATE)
    audio = np.concatenate([lead, request, gap, interrupt, silence(1.0)])
    hub = AudioHub()
    sink = MemorySink()

    async def respond(text):
        return "The weather today is sunny with a light breeze and a high of twenty four."

    assistant = make_assistant(
        hub,
        vad=SileroVAD(real.silero),
        stt=FakeSTT(["weather", "stop"], delay_s=0.0),
        tts=FakeTTS(delay_s=0.02, chunk_s=1.0),
        sink=sink,
        responder=respond,
        follow_up_s=10,
    )
    source = WavSource(audio, SAMPLE_RATE)
    await run_with(source, assistant, hub)
    assert sink.flushes, "barge-in never fired"
    flushed_at = sink.flushes[0][0]
    onset_frame = round(onset * SAMPLE_RATE) // FRAME_SAMPLES
    speech_frames = [
        i for i in range(onset_frame, onset_frame + 30) if np.abs(frames_of(audio)[i]).max() > 1500
    ]
    first = speech_frames[0]
    latency = flushed_at - source.emitted_at[first]
    print(f"\nreal Silero barge-in {latency * 1000:.1f} ms")
    assert 0 <= latency < BARGE_IN_BUDGET_S, f"barge-in took {latency * 1000:.1f} ms"


@needs_models
async def test_real_wake_word_hey_jarvis(kokoro):
    from backend.l1_io.wakeword import OpenWakeWordDetector

    detector = OpenWakeWordDetector("hey_jarvis", threshold=0.5, refractory_s=0)
    phrase = await kokoro_speech(kokoro, "Hey Jarvis.")
    audio = np.concatenate([silence(0.5), phrase, silence(1.0)])
    frames = frames_of(audio)
    fired_at = next(i for i, f in enumerate(frames) if detector.process(f))
    assert fired_at > 0

    other = await kokoro_speech(kokoro, "Good morning everyone.")
    other_frames = frames_of(np.concatenate([other, silence(1.0)]))
    detector.reset()
    fresh = OpenWakeWordDetector("hey_jarvis", threshold=0.5, refractory_s=0)
    reused_scores, fresh_scores = [], []
    for frame in other_frames:
        assert not detector.process(frame)
        assert not fresh.process(frame)
        reused_scores.append(detector.last_score)
        fresh_scores.append(fresh.last_score)
    assert reused_scores == pytest.approx(fresh_scores, abs=1e-6)


@needs_models
async def test_wake_detector_reset_clears_stale_audio_features(kokoro):
    from backend.l1_io.wakeword import OpenWakeWordDetector

    detector = OpenWakeWordDetector("hey_jarvis", threshold=1.1)
    phrase = await kokoro_speech(kokoro, "Hey Jarvis.")
    for frame in frames_of(np.concatenate([silence(0.3), phrase])):
        detector.process(frame)
    assert detector.last_score > 0.5
    detector.reset()
    fresh = OpenWakeWordDetector("hey_jarvis", threshold=1.1)
    for frame in frames_of(silence(0.5)):
        detector.process(frame)
        fresh.process(frame)
        assert detector.last_score == pytest.approx(fresh.last_score, abs=1e-6)
    assert detector.last_score < 0.1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows clipboard")
def test_windows_clipboard_round_trip():
    from backend.core.winutil import foreground_app, get_clipboard_text, set_clipboard_text

    previous = get_clipboard_text()
    try:
        set_clipboard_text("नमस्ते OmniDesk ✓")
        assert get_clipboard_text() == "नमस्ते OmniDesk ✓"
    finally:
        if previous is not None:
            set_clipboard_text(previous)
    assert foreground_app().endswith(".exe")


async def test_cancelling_the_assistant_propagates():
    hub = AudioHub()
    stt = FakeSTT(delay_s=5.0)
    assistant = make_assistant(hub, stt=stt)
    runner = asyncio.create_task(assistant.run())
    audio = np.concatenate([silence(0.2), speech_like(0.5), silence(0.5)])
    await WavSource(audio, SAMPLE_RATE, realtime=False).run(hub)
    await asyncio.sleep(0.05)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(runner, 0.2)
    assert runner.cancelled()
    assert assistant.turns[0].interrupted
