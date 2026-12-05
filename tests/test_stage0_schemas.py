from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import BaseModel, ValidationError

from backend.core.schemas import (
    PAYLOAD_MODELS,
    AgentEvent,
    EmergencyHalt,
    ErrorInfo,
    EventType,
    ExecutionMode,
    Layer,
    ModeChanged,
    ModelUsage,
    RiskTier,
    ThoughtChunk,
    ThoughtSteered,
    ToolCall,
    ToolResult,
)
from backend.core.settings import Settings

TOOL_CALL = ToolCall(
    name="files.write",
    arguments={"path": "notes/a.txt", "content": "hi"},
    risk_tier=RiskTier.STANDARD,
)

TYPED_PAYLOADS: list[tuple[EventType, BaseModel]] = [
    (EventType.THOUGHT_CHUNK, ThoughtChunk(stream_id="s1", index=0, text="Let me think")),
    (
        EventType.THOUGHT_STEERED,
        ThoughtSteered(
            stream_id="s1",
            cut_offset=6,
            kept_prefix="Let me",
            steering_text="use the browser instead",
            strategy="synthetic_continuation",
        ),
    ),
    (EventType.TOOL_CALL_REQUESTED, TOOL_CALL),
    (
        EventType.TOOL_RESULT,
        ToolResult(call_id=TOOL_CALL.id, ok=True, output={"bytes": 2}, duration_ms=3.5),
    ),
    (
        EventType.USAGE_RECORDED,
        ModelUsage(
            provider="gemini",
            model="gemini-flash",
            prompt_tokens=120,
            completion_tokens=40,
            ttft_ms=210.0,
            cost_usd=0.0,
        ),
    ),
    (
        EventType.MODE_CHANGED,
        ModeChanged(previous=ExecutionMode.AUTO, current=ExecutionMode.MANUAL),
    ),
    (EventType.EMERGENCY_HALT, EmergencyHalt(reason="hotkey", triggered_by="kill_switch")),
    (EventType.ERROR, ErrorInfo(message="boom", error_type="RuntimeError", recoverable=False)),
]


def test_every_typed_event_has_a_fixture():
    assert {t for t, _ in TYPED_PAYLOADS} == set(PAYLOAD_MODELS)


@pytest.mark.parametrize(("event_type", "payload"), TYPED_PAYLOADS, ids=lambda x: str(x))
def test_typed_event_json_round_trip(event_type, payload):
    event = AgentEvent(
        type=event_type,
        source=Layer.L3_REASONING,
        session_id="sess",
        correlation_id="corr",
        payload=payload,
    )
    restored = AgentEvent.model_validate_json(event.model_dump_json())
    assert restored == event
    assert restored.typed_payload() == payload


def test_untyped_event_accepts_free_payload():
    event = AgentEvent(type=EventType.USER_INPUT, source=Layer.UI, payload={"text": "open notepad"})
    assert AgentEvent.model_validate_json(event.model_dump_json()) == event
    with pytest.raises(TypeError):
        event.typed_payload()


def test_typed_event_payload_dict_is_validated():
    with pytest.raises(ValidationError):
        AgentEvent(type=EventType.THOUGHT_CHUNK, source=Layer.L3_REASONING, payload={"text": "x"})
    with pytest.raises(ValidationError):
        AgentEvent(
            type=EventType.THOUGHT_CHUNK,
            source=Layer.L3_REASONING,
            payload={"stream_id": "s", "index": 0, "text": "x", "rogue": 1},
        )


def test_payload_model_mismatch_rejected():
    with pytest.raises(ValidationError, match="must be ToolCall"):
        AgentEvent(
            type=EventType.TOOL_CALL_REQUESTED,
            source=Layer.L3_REASONING,
            payload=ThoughtChunk(stream_id="s", index=0, text="x"),
        )


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (ToolCall, {"name": "x", "risk_tier": 0, "extra": 1}),
        (ToolResult, {"call_id": "c", "ok": True, "duration_ms": 1, "extra": 1}),
        (
            ModelUsage,
            {"provider": "p", "model": "m", "prompt_tokens": 1, "completion_tokens": 1, "extra": 1},
        ),
        (ThoughtChunk, {"stream_id": "s", "index": 0, "text": "", "extra": 1}),
        (AgentEvent, {"type": "user_input", "source": "ui", "extra": 1}),
    ],
)
def test_extra_fields_rejected(model, data):
    with pytest.raises(ValidationError, match="extra"):
        model.model_validate(data)


def test_invalid_enums_rejected():
    with pytest.raises(ValidationError):
        AgentEvent(type="not_an_event", source=Layer.UI)
    with pytest.raises(ValidationError):
        AgentEvent(type=EventType.USER_INPUT, source="l9_magic")
    with pytest.raises(ValidationError):
        ToolCall(name="x", risk_tier=3)
    with pytest.raises(ValidationError):
        ModeChanged(previous="auto", current="yolo")


def test_enum_values_are_stable():
    assert [m.value for m in ExecutionMode] == ["manual", "auto", "autonomous"]
    assert [int(t) for t in RiskTier] == [0, 1, 2]
    assert EventType.THOUGHT_CHUNK.value == "thought_chunk"
    assert EventType.THOUGHT_STEERED.value == "thought_steered"


@pytest.mark.parametrize("name", ["", "1tool", "rm -rf", "files/write", "a" * 129])
def test_tool_name_pattern(name):
    with pytest.raises(ValidationError):
        ToolCall(name=name, risk_tier=RiskTier.READ_ONLY)


def test_tool_result_status_consistency():
    with pytest.raises(ValidationError):
        ToolResult(call_id="c", ok=True, error="oops", duration_ms=1)
    with pytest.raises(ValidationError):
        ToolResult(call_id="c", ok=False, duration_ms=1)
    with pytest.raises(ValidationError):
        ToolResult(call_id="c", ok=True, duration_ms=-1)
    assert ToolResult(call_id="c", ok=False, error="denied", duration_ms=0).error == "denied"


def test_thought_steered_offset_must_match_prefix():
    with pytest.raises(ValidationError, match="cut_offset"):
        ThoughtSteered(
            stream_id="s",
            cut_offset=3,
            kept_prefix="Let me",
            steering_text="x",
            strategy="native_prefill",
        )
    with pytest.raises(ValidationError):
        ThoughtSteered(
            stream_id="s", cut_offset=0, kept_prefix="", steering_text="", strategy="native_prefill"
        )


def test_model_usage_bounds_and_total():
    usage = ModelUsage(provider="groq", model="m", prompt_tokens=10, completion_tokens=5)
    assert usage.total_tokens == 15
    for field in ("prompt_tokens", "completion_tokens", "cost_usd", "ttft_ms"):
        with pytest.raises(ValidationError):
            ModelUsage(**{**usage.model_dump(), field: -1})


def test_timestamps_must_be_aware_and_are_normalized_to_utc():
    with pytest.raises(ValidationError, match="timezone-aware"):
        AgentEvent(type=EventType.USER_INPUT, source=Layer.UI, timestamp=datetime(2026, 1, 1))
    ist = timezone(timedelta(hours=5, minutes=30))
    event = AgentEvent(
        type=EventType.USER_INPUT,
        source=Layer.UI,
        timestamp=datetime(2026, 1, 1, 5, 30, tzinfo=ist),
    )
    assert event.timestamp == datetime(2026, 1, 1, tzinfo=UTC)
    assert event.timestamp.utcoffset() == timedelta(0)


def test_event_is_immutable_and_ids_unique():
    a = AgentEvent(type=EventType.USER_INPUT, source=Layer.UI)
    b = AgentEvent(type=EventType.USER_INPUT, source=Layer.UI)
    assert a.id != b.id
    with pytest.raises(ValidationError):
        a.type = EventType.ERROR


def test_mutable_models_validate_on_assignment():
    call = ToolCall(name="files.read", risk_tier=RiskTier.READ_ONLY)
    with pytest.raises(ValidationError):
        call.risk_tier = 7


def test_settings_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("OMNIDESK_WORKSPACE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("OMNIDESK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OMNIDESK_DEFAULT_MODE", "manual")
    settings = Settings(_env_file=None)
    assert settings.workspace_root == (tmp_path / "ws").resolve()
    assert settings.db_path == (tmp_path / "data").resolve() / "omnidesk.db"
    assert settings.default_mode is ExecutionMode.MANUAL
    monkeypatch.setenv("OMNIDESK_DEFAULT_MODE", "reckless")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
