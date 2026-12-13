import asyncio
import io
import time

import httpx
import numpy as np
import pytest
import soundfile as sf
from pydantic import SecretStr

from backend.core.settings import Settings
from backend.l1_io.stt import CloudSTTError, FasterWhisperSTT, GroqSTT, HedgedSTT, Transcript
from backend.l1_io.voice_stack import build_stt

AUDIO = (np.sin(np.linspace(0, 200, 16_000)) * 0.3).astype(np.float32)


class FakeSTT:
    def __init__(
        self,
        text: str,
        *,
        delay: float = 0.0,
        error: Exception | None = None,
        source: str = "local",
    ) -> None:
        self.text = text
        self.delay = delay
        self.error = error
        self.source = source
        self.started = 0
        self.cancelled = 0

    async def transcribe(self, audio: np.ndarray) -> Transcript:
        self.started += 1
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.error is not None:
            raise self.error
        return Transcript(text=self.text, source=self.source)


def cloud(text: str = "Virat Kohli is the best batsman in the world", **kw: object) -> FakeSTT:
    return FakeSTT(text, source="cloud", **kw)  # type: ignore[arg-type]


def hedged(c: FakeSTT, local: FakeSTT, **kw: float) -> HedgedSTT:
    options = {"hedge_s": 0.1, "deadline_s": 0.3, "cooldown_s": 60.0} | kw
    return HedgedSTT(c, local, **options)


async def test_groq_request_shape_and_flac_roundtrip() -> None:
    seen: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["url"] = str(request.url)
        body = request.read()
        seen["body"] = body
        start = body.index(b"fLaC")
        end = body.index(b"\r\n--", start)
        decoded, rate = sf.read(io.BytesIO(body[start:end]), dtype="float32")
        seen["rate"] = rate
        seen["samples"] = len(decoded)
        return httpx.Response(200, json={"text": "  hello world "})

    stt = GroqSTT("gsk_test", language="en", transport=httpx.MockTransport(handler))
    result = await stt.transcribe(AUDIO)
    await stt.aclose()

    assert result.text == "hello world"
    assert result.source == "cloud"
    assert seen["auth"] == "Bearer gsk_test"
    assert str(seen["url"]).endswith("/openai/v1/audio/transcriptions")
    body = seen["body"]
    assert isinstance(body, bytes)
    for field in (b'name="model"', b"whisper-large-v3-turbo", b'name="language"', b"en"):
        assert field in body
    assert seen["rate"] == 16_000
    assert seen["samples"] == len(AUDIO)


async def test_groq_maps_http_errors_with_status() -> None:
    stt = GroqSTT("k", transport=httpx.MockTransport(lambda r: httpx.Response(429, json={})))
    with pytest.raises(CloudSTTError) as info:
        await stt.transcribe(AUDIO)
    assert info.value.status == 429
    await stt.aclose()


async def test_groq_network_error_is_cloud_error_without_key_leak() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    stt = GroqSTT("gsk_secret", transport=httpx.MockTransport(boom))
    with pytest.raises(CloudSTTError) as info:
        await stt.transcribe(AUDIO)
    assert "gsk_secret" not in str(info.value)
    await stt.aclose()


async def test_fast_cloud_never_starts_local() -> None:
    c, local = cloud(delay=0.01), FakeSTT("we are at woolik")
    stt = hedged(c, local)
    result = await stt.transcribe(AUDIO)
    assert result.source == "cloud"
    assert "Kohli" in result.text
    assert local.started == 0


async def test_slow_cloud_within_deadline_still_wins() -> None:
    c, local = cloud(delay=0.2), FakeSTT("local", delay=0.01)
    stt = hedged(c, local)
    result = await stt.transcribe(AUDIO)
    assert result.source == "cloud"
    assert local.started == 1
    assert local.cancelled == 0


async def test_slow_local_is_cancelled_when_cloud_wins() -> None:
    c, local = cloud(delay=0.2), FakeSTT("local", delay=5)
    result = await hedged(c, local).transcribe(AUDIO)
    await asyncio.sleep(0)
    assert result.source == "cloud"
    assert local.cancelled == 1


async def test_cloud_past_deadline_falls_back_to_local() -> None:
    c, local = cloud(delay=5), FakeSTT("local text", delay=0.01)
    stt = hedged(c, local)
    started = time.perf_counter()
    result = await stt.transcribe(AUDIO)
    elapsed = time.perf_counter() - started
    await asyncio.sleep(0)
    assert result.text == "local text"
    assert result.source == "local"
    assert elapsed < 1.0
    assert c.cancelled == 1
    assert stt.cloud_available


async def test_immediate_cloud_error_goes_local_and_cools_down() -> None:
    c = cloud(error=CloudSTTError("HTTP 429", status=429))
    local = FakeSTT("local text")
    stt = hedged(c, local, hedge_s=1.0, deadline_s=2.0)
    started = time.perf_counter()
    result = await stt.transcribe(AUDIO)
    assert result.source == "local"
    assert time.perf_counter() - started < 0.5
    assert not stt.cloud_available

    await stt.transcribe(AUDIO)
    assert c.started == 1
    assert local.started == 2


async def test_rejected_key_disables_cloud() -> None:
    c = cloud(error=CloudSTTError("HTTP 401", status=401))
    stt = hedged(c, FakeSTT("local"), cooldown_s=0.0)
    await stt.transcribe(AUDIO)
    await stt.transcribe(AUDIO)
    assert c.started == 1


async def test_cloud_recovers_after_cooldown() -> None:
    c = cloud(error=CloudSTTError("network error"))
    stt = hedged(c, FakeSTT("local"), cooldown_s=0.05)
    await stt.transcribe(AUDIO)
    await asyncio.sleep(0.06)
    c.error = None
    result = await stt.transcribe(AUDIO)
    assert result.source == "cloud"


async def test_cloud_error_after_hedge_waits_for_local() -> None:
    c = cloud(delay=0.15, error=CloudSTTError("HTTP 500", status=500))
    local = FakeSTT("local text", delay=0.1)
    result = await hedged(c, local).transcribe(AUDIO)
    assert result.text == "local text"


def test_rejects_hedge_after_deadline() -> None:
    with pytest.raises(ValueError):
        HedgedSTT(cloud(), FakeSTT("x"), hedge_s=2.0, deadline_s=1.0)


class Vault:
    def __init__(self, key: str | None) -> None:
        self.key = key

    def get(self, provider: str) -> SecretStr | None:
        assert provider == "groq"
        return SecretStr(self.key) if self.key else None


@pytest.fixture
def no_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FasterWhisperSTT, "__init__", lambda self, *a, **k: None)


async def test_build_stt_uses_hedged_cloud_when_key_present(no_whisper: None, tmp_path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path)
    stt = build_stt(settings, vault=Vault("gsk_x"))
    assert isinstance(stt, HedgedSTT)
    assert isinstance(stt.cloud, GroqSTT)
    assert stt.cloud.model == "whisper-large-v3-turbo"
    assert (stt.hedge_s, stt.deadline_s) == (0.5, 1.5)
    await stt.cloud.aclose()


def test_build_stt_without_key_is_local(no_whisper: None, tmp_path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert isinstance(build_stt(settings, vault=Vault(None)), FasterWhisperSTT)


def test_build_stt_local_backend_ignores_key(no_whisper: None, tmp_path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path, stt_backend="local")
    assert isinstance(build_stt(settings, vault=Vault("gsk_x")), FasterWhisperSTT)
