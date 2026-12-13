import asyncio

import numpy as np
import pytest

from backend.cli import main
from backend.core.bus import EventBus
from backend.core.schemas import EventType
from backend.l1_io.audio import SAMPLE_RATE, AudioHub, WavSource, frames_of
from backend.l1_io.dictation import (
    PushToTalk,
    SmartDictation,
    clean_transcript,
    format_for_app,
    parse_combo,
    profile_for,
)
from tests.voice_fakes import FakeSTT, speech_like


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Um, so I I think we should, uh, ship it.", "so I think we should ship it."),
        (
            "Hmm the the build is broken new line please check.",
            "the build is broken\nplease check.",
        ),
        ("Dear team new paragraph the report is attached", "Dear team\n\nthe report is attached"),
        ("Are you free at 5?.", "Are you free at 5?"),
        ("Erm, okay,, sure", "okay, sure"),
        (
            "I will err on the side of the summer hummus",
            "I will err on the side of the summer hummus",
        ),
        ("uh", ""),
    ],
)
def test_clean_transcript(raw, clean):
    assert clean_transcript(raw) == clean


@pytest.mark.parametrize(
    ("text", "app", "expected"),
    [
        ("Git status.", "WindowsTerminal.exe", "git status"),
        ("NASA rocks.", "code.exe", "NASA rocks"),
        ("Two lines.\nSecond.", "code.exe", "Two lines.\nSecond."),
        ("See you at 5.", "Slack.exe", "See you at 5"),
        ("Wait... what", "slack.exe", "Wait... what"),
        ("the report is attached", "outlook.exe", "The report is attached."),
        (
            "dear team\n\nthe report is attached",
            "winword.exe",
            "Dear team\n\nThe report is attached.",
        ),
        ("is it done?", "chrome.exe", "Is it done?"),
        ("", "chrome.exe", ""),
    ],
)
def test_format_for_app(text, app, expected):
    assert format_for_app(text, app) == expected


def test_profiles():
    assert profile_for("PWSH.EXE") == "code"
    assert profile_for("telegram.exe") == "chat"
    assert profile_for("") == "prose"


class RecordingPaster:
    def __init__(self):
        self.pasted: list[str] = []

    async def paste(self, text):
        self.pasted.append(text)


async def test_smart_dictation_end_to_end():
    hub = AudioHub(preroll_s=0.5)
    stt = FakeSTT(["um, send the report to priya new line thanks"], delay_s=0.01)
    paster = RecordingPaster()
    async with EventBus() as bus:
        events = []
        bus.subscribe(events.append, EventType.DICTATION)
        dictation = SmartDictation(
            hub=hub, stt=stt, paster=paster, app_name=lambda: "outlook.exe", bus=bus
        )
        for frame in frames_of(speech_like(0.3)):
            hub.publish(frame)
        await dictation.start()
        assert dictation.active
        for frame in frames_of(speech_like(1.0)):
            hub.publish(frame)
            await asyncio.sleep(0)
        result = await dictation.stop()
        await bus.wait_idle()
    assert result.text == "Send the report to priya\nThanks."
    assert paster.pasted == [result.text]
    assert 1.0 <= result.audio_s <= 1.35
    assert events[0].payload["app"] == "outlook.exe"
    assert not dictation.active
    assert await dictation.stop() is None


async def test_too_short_or_silent_dictation_pastes_nothing():
    hub = AudioHub()
    paster = RecordingPaster()
    dictation = SmartDictation(
        hub=hub, stt=FakeSTT(["um"]), paster=paster, app_name=lambda: "", min_s=0.3
    )
    await dictation.start()
    hub.publish(np.zeros(512, np.int16))
    assert await dictation.stop() is None
    await dictation.start()
    source = WavSource(speech_like(0.6), SAMPLE_RATE, realtime=False)
    for frame in source.frames:
        hub.publish(frame)
        await asyncio.sleep(0)
    assert await dictation.stop() is None
    assert paster.pasted == []


def test_push_to_talk_fires_once_and_waits_for_full_release():
    log = []
    ptt = PushToTalk(
        parse_combo("Ctrl + Alt + Space"),
        on_press=lambda: log.append("down"),
        on_release=lambda: log.append("up"),
    )
    ptt.key_down("ctrl")
    ptt.key_down("alt")
    assert log == []
    ptt.key_down("space")
    ptt.key_down("space")
    assert log == ["down"]
    ptt.key_up("space")
    ptt.key_up("ctrl")
    assert log == ["down"]
    ptt.key_up("alt")
    assert log == ["down", "up"]
    with pytest.raises(ValueError):
        parse_combo(" + ")


def test_voice_command_without_models_explains_setup(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OMNIDESK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OMNIDESK_WORKSPACE_ROOT", str(tmp_path / "ws"))
    assert main(["voice", "--no-hotkey"]) == 1
    assert "voice-setup" in capsys.readouterr().err


def test_blank_whisper_language_means_auto(monkeypatch):
    from backend.core.settings import Settings

    monkeypatch.setenv("OMNIDESK_WHISPER_LANGUAGE", "  ")
    assert Settings(_env_file=None).whisper_language is None
    monkeypatch.setenv("OMNIDESK_WHISPER_LANGUAGE", "hi")
    assert Settings(_env_file=None).whisper_language == "hi"
