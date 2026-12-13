from __future__ import annotations

import asyncio
import logging
import sys
from dataclasses import dataclass
from typing import Any

from backend.core.settings import Settings
from backend.l1_io.ducking import Ducker, NullDucker, PycawDucker
from backend.l1_io.models import VoicePaths
from backend.l1_io.stt import FasterWhisperSTT, GroqSTT, HedgedSTT, SpeechToText
from backend.l1_io.tts import FallbackTTS, KokoroTTS, PiperTTS, TextToSpeech
from backend.l1_io.vad import SileroVAD
from backend.l1_io.wakeword import OpenWakeWordDetector

logger = logging.getLogger(__name__)


class VoiceSetupError(RuntimeError):
    pass


@dataclass
class VoiceComponents:
    vad: SileroVAD
    stt: SpeechToText
    tts: TextToSpeech
    wake: OpenWakeWordDetector | None
    ducker: Ducker

    def close(self) -> None:
        for part in (self.stt, self.tts):
            closer = getattr(part, "close", None)
            if closer is not None:
                closer()


def whisper_options(settings: Settings, *, dictation: bool = False) -> dict[str, object]:
    return {
        "model": (settings.dictation_model if dictation else None) or settings.whisper_model,
        "language": settings.whisper_language,
        "cpu_threads": settings.whisper_threads,
        "beam_size": settings.dictation_beam_size if dictation else settings.whisper_beam_size,
        "hotwords": settings.whisper_vocabulary.strip() or None,
    }


def build_local_stt(settings: Settings, *, dictation: bool = False) -> FasterWhisperSTT:
    options = whisper_options(settings, dictation=dictation)
    model = str(options.pop("model"))
    return FasterWhisperSTT(model, download_root=VoicePaths(settings.models_dir).whisper, **options)


def build_stt(settings: Settings, *, dictation: bool = False, vault: Any = None) -> SpeechToText:
    local = build_local_stt(settings, dictation=dictation)
    if settings.stt_backend != "cloud":
        return local
    from backend.l3_reasoning.key_vault import KeyVault

    key = (vault or KeyVault()).get("groq")
    if key is None:
        logger.info("no Groq key; using local speech-to-text only")
        return local
    cloud = GroqSTT(
        key.get_secret_value(), model=settings.cloud_stt_model, language=settings.whisper_language
    )
    return HedgedSTT(cloud, local, hedge_s=settings.stt_hedge_s, deadline_s=settings.stt_deadline_s)


async def prepare_stt(stt: SpeechToText, *, warm_local: bool = True) -> None:
    from backend.l1_io.stt import warm as warm_whisper

    if warm_local:
        await asyncio.to_thread(warm_whisper, getattr(stt, "local", stt))
    cloud = getattr(stt, "cloud", None)
    if cloud is not None and hasattr(cloud, "warm"):
        await cloud.warm()


async def close_stt(stt: SpeechToText) -> None:
    closer = getattr(stt, "close", None)
    if closer is not None:
        closer()
    cloud = getattr(stt, "cloud", None)
    if cloud is not None and hasattr(cloud, "aclose"):
        await cloud.aclose()


def build_tts(settings: Settings, paths: VoicePaths) -> TextToSpeech:
    kokoro: Any = None
    piper: Any = None
    if paths.kokoro_model.exists() and paths.kokoro_voices.exists():
        kokoro = KokoroTTS(paths.kokoro_model, paths.kokoro_voices, voice=settings.tts_voice)
    piper_path = paths.piper(settings.piper_voice)
    if piper_path.exists():
        try:
            piper = PiperTTS(piper_path)
        except Exception as exc:
            logger.warning("Piper voice could not load (%s)", type(exc).__name__)
    if kokoro is not None and piper is not None:
        return FallbackTTS(kokoro, piper)
    if kokoro is not None or piper is not None:
        return kokoro or piper
    raise VoiceSetupError("no TTS voice found; run `python -m backend.cli voice-setup` first")


def build_voice(
    settings: Settings, *, wake_word: bool = True, warm: bool = True
) -> VoiceComponents:
    paths = VoicePaths(settings.models_dir)
    if not paths.silero.exists():
        raise VoiceSetupError("voice models missing; run `python -m backend.cli voice-setup` first")
    vad = SileroVAD(paths.silero)
    stt = build_stt(settings)
    tts = build_tts(settings, paths)
    wake = (
        OpenWakeWordDetector(settings.wake_word, threshold=settings.wake_threshold)
        if wake_word
        else None
    )
    ducker: Ducker = (
        PycawDucker(factor=settings.duck_factor) if sys.platform == "win32" else NullDucker()
    )
    if warm:
        from backend.l1_io.stt import warm as warm_stt

        warm_stt(getattr(stt, "local", stt))
        warmer = getattr(tts, "warm", None) or getattr(getattr(tts, "primary", None), "warm", None)
        if warmer is not None:
            warmer()
    return VoiceComponents(vad=vad, stt=stt, tts=tts, wake=wake, ducker=ducker)
