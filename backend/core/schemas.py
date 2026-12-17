from __future__ import annotations

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return uuid4().hex


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ExecutionMode(StrEnum):
    MANUAL = "manual"
    AUTO = "auto"
    AUTONOMOUS = "autonomous"


class RiskTier(IntEnum):
    READ_ONLY = 0
    STANDARD = 1
    SENSITIVE = 2


class Layer(StrEnum):
    CORE = "core"
    L1_IO = "l1_io"
    L2_PERCEPTION = "l2_perception"
    L3_REASONING = "l3_reasoning"
    L4_MEMORY = "l4_memory"
    L5_EXECUTION = "l5_execution"
    L6_VERIFICATION = "l6_verification"
    UI = "ui"
    REMOTE = "remote"


class EventType(StrEnum):
    SESSION_STARTED = "session_started"
    SESSION_ENDED = "session_ended"
    USER_INPUT = "user_input"
    ASSISTANT_MESSAGE = "assistant_message"
    THOUGHT_CHUNK = "thought_chunk"
    THOUGHT_STEERED = "thought_steered"
    TOOL_CALL_REQUESTED = "tool_call_requested"
    PERMISSION_REQUESTED = "permission_requested"
    PERMISSION_GRANTED = "permission_granted"
    PERMISSION_DENIED = "permission_denied"
    PERMISSION_TIMEOUT = "permission_timeout"
    TOOL_RESULT = "tool_result"
    STATE_VERIFIED = "state_verified"
    NO_STATE_CHANGE = "no_state_change"
    LOOP_DETECTED = "loop_detected"
    MODE_CHANGED = "mode_changed"
    USAGE_RECORDED = "usage_recorded"
    BUDGET_EXCEEDED = "budget_exceeded"
    CHECKPOINT_SAVED = "checkpoint_saved"
    ERROR = "error"
    EMERGENCY_HALT = "emergency_halt"
    VOICE_STATE = "voice_state"
    BARGE_IN = "barge_in"
    DICTATION = "dictation"
    PLAN_UPDATED = "plan_updated"


class ToolCall(StrictModel):
    id: str = Field(default_factory=new_id, min_length=1)
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_.\-]{0,127}$")
    arguments: dict[str, Any] = Field(default_factory=dict)
    risk_tier: RiskTier


class ToolResult(StrictModel):
    call_id: str = Field(min_length=1)
    ok: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = Field(ge=0)
    verified: bool | None = None

    @model_validator(mode="after")
    def _error_matches_status(self) -> ToolResult:
        if self.ok and self.error is not None:
            raise ValueError("successful result must not carry an error")
        if not self.ok and not self.error:
            raise ValueError("failed result must carry an error message")
        return self


class ModelUsage(StrictModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    ttft_ms: float | None = Field(default=None, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    is_byok: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ThoughtChunk(StrictModel):
    stream_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    text: str


class ThoughtSteered(StrictModel):
    stream_id: str = Field(min_length=1)
    cut_offset: int = Field(ge=0)
    kept_prefix: str
    steering_text: str = Field(min_length=1)
    strategy: Literal["native_prefill", "synthetic_continuation"]

    @model_validator(mode="after")
    def _offset_matches_prefix(self) -> ThoughtSteered:
        if self.cut_offset != len(self.kept_prefix):
            raise ValueError("cut_offset must equal len(kept_prefix)")
        return self


class ModeChanged(StrictModel):
    previous: ExecutionMode
    current: ExecutionMode


class EmergencyHalt(StrictModel):
    reason: str = Field(min_length=1)
    triggered_by: str = Field(min_length=1)


class ErrorInfo(StrictModel):
    message: str = Field(min_length=1)
    error_type: str = Field(min_length=1)
    recoverable: bool = True


PAYLOAD_MODELS: dict[EventType, type[StrictModel]] = {
    EventType.THOUGHT_CHUNK: ThoughtChunk,
    EventType.THOUGHT_STEERED: ThoughtSteered,
    EventType.TOOL_CALL_REQUESTED: ToolCall,
    EventType.TOOL_RESULT: ToolResult,
    EventType.USAGE_RECORDED: ModelUsage,
    EventType.MODE_CHANGED: ModeChanged,
    EventType.EMERGENCY_HALT: EmergencyHalt,
    EventType.ERROR: ErrorInfo,
}


class AgentEvent(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(default_factory=new_id, min_length=1)
    type: EventType
    source: Layer
    session_id: str | None = None
    correlation_id: str | None = None
    timestamp: datetime = Field(default_factory=utc_now)
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def _require_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("payload", mode="before")
    @classmethod
    def _validate_payload(cls, value: Any, info: ValidationInfo) -> Any:
        model = PAYLOAD_MODELS.get(info.data.get("type"))
        if isinstance(value, BaseModel):
            if model is not None and not isinstance(value, model):
                raise ValueError(
                    f"payload for {info.data['type']} must be {model.__name__}, "
                    f"got {type(value).__name__}"
                )
            value = value.model_dump(mode="json")
        if model is not None:
            value = model.model_validate(value).model_dump(mode="json")
        return value

    def typed_payload(self) -> StrictModel:
        model = PAYLOAD_MODELS.get(self.type)
        if model is None:
            raise TypeError(f"{self.type} has no typed payload model")
        return model.model_validate(self.payload)
