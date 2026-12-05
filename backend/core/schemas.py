from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid4().hex


class ExecutionMode(StrEnum):
    MANUAL = "manual"
    AUTO = "auto"
    AUTONOMOUS = "autonomous"


class RiskTier(StrEnum):
    TIER_0 = "tier_0"
    TIER_1 = "tier_1"
    TIER_2 = "tier_2"


class EventType(StrEnum):
    USER_INPUT = "user_input"
    MODE_CHANGED = "mode_changed"
    MODEL_CHANGED = "model_changed"
    THOUGHT_CHUNK = "thought_chunk"
    THOUGHT_STEERED = "thought_steered"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_DECISION = "approval_decision"
    VERIFICATION_RESULT = "verification_result"
    USAGE_RECORDED = "usage_recorded"
    EMERGENCY_HALT = "emergency_halt"
    SYSTEM_ERROR = "system_error"


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(default_factory=new_id)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    risk_tier: RiskTier = RiskTier.TIER_0
    requires_verification: bool = False


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    success: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = Field(ge=0.0)


class ModelUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    usage_id: str = Field(default_factory=new_id)
    session_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0, default=0.0)
    ttft_ms: float = Field(ge=0.0, default=0.0)
    is_byok: bool = False
    timestamp: datetime = Field(default_factory=utc_now)


class AgentEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=new_id)
    session_id: str = Field(min_length=1)
    event_type: EventType
    source_layer: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)