import pytest
from pydantic import ValidationError

from backend.core.schemas import (
    AgentEvent,
    EventType,
    ExecutionMode,
    ModelUsage,
    RiskTier,
    ToolCall,
    ToolResult,
)


def test_agent_event_roundtrip() -> None:
    event = AgentEvent(
        session_id="sess_001",
        event_type=EventType.TOOL_CALL,
        source_layer="l3_reasoning",
        payload={"tool_name": "read_file", "path": "notes.txt"},
    )
    raw = event.model_dump_json()
    restored = AgentEvent.model_validate_json(raw)
    assert restored == event
    assert restored.timestamp.tzinfo is not None


def test_tool_call_and_result_roundtrip() -> None:
    call = ToolCall(
        tool_name="delete_file",
        arguments={"path": "temp.txt"},
        risk_tier=RiskTier.TIER_2,
        requires_verification=True,
    )
    assert ToolCall.model_validate_json(call.model_dump_json()) == call

    result = ToolResult(
        call_id=call.call_id,
        tool_name=call.tool_name,
        success=True,
        output={"deleted": True},
        duration_ms=12.4,
    )
    assert ToolResult.model_validate_json(result.model_dump_json()) == result


def test_model_usage_validation() -> None:
    usage = ModelUsage(
        session_id="sess_001",
        provider="gemini",
        model="gemini-3.8-flash",
        prompt_tokens=500,
        completion_tokens=120,
        cost_usd=0.0,
        ttft_ms=210.5,
        is_byok=False,
    )
    assert ModelUsage.model_validate_json(usage.model_dump_json()) == usage

    with pytest.raises(ValidationError):
        ModelUsage(
            session_id="sess_001",
            provider="gemini",
            model="gemini-3.8-flash",
            prompt_tokens=-1,
            completion_tokens=10,
        )


def test_forbid_extra_fields_and_invalid_enums() -> None:
    with pytest.raises(ValidationError):
        AgentEvent(
            session_id="sess_001",
            event_type=EventType.USER_INPUT,
            source_layer="l1_io",
            unknown_field="bad",
        )

    with pytest.raises(ValueError):
        ExecutionMode("invalid_mode")