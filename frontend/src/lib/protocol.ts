export type Mode = "manual" | "auto" | "autonomous";

export const MODES: Mode[] = ["manual", "auto", "autonomous"];

export type EventType =
  | "session_started"
  | "session_ended"
  | "user_input"
  | "assistant_message"
  | "thought_chunk"
  | "thought_steered"
  | "tool_call_requested"
  | "permission_requested"
  | "permission_granted"
  | "permission_denied"
  | "permission_timeout"
  | "tool_result"
  | "state_verified"
  | "no_state_change"
  | "loop_detected"
  | "mode_changed"
  | "usage_recorded"
  | "budget_exceeded"
  | "checkpoint_saved"
  | "error"
  | "emergency_halt"
  | "voice_state"
  | "barge_in"
  | "dictation"
  | "plan_updated";

export interface AgentEvent {
  id: string;
  type: EventType;
  source: string;
  session_id: string | null;
  correlation_id: string | null;
  timestamp: string;
  payload: Record<string, any>;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  risk_tier: number;
}

export interface PendingApproval {
  call: ToolCall;
  summary: string | null;
  timeout_s: number;
}

export interface RunInfo {
  run_id?: string;
  status: string;
  text?: string;
  error?: string | null;
  steps?: number;
}

export const API_VERSION = 2;

export type MicState = "idle" | "recording" | "transcribing" | "error";

export interface Snapshot {
  api_version?: number;
  mic_available?: boolean;
  mode: Mode;
  halted: boolean;
  halt_reason: string | null;
  busy: boolean;
  goal: string;
  session_id: string | null;
  pro: boolean;
  model: string | null;
  voice: { enabled: boolean; available: boolean; error: string | null };
  usage: { tokens: number; cost_usd: number; calls: number };
  pending: PendingApproval[];
  last_run: RunInfo | null;
}

export type ServerMessage =
  | { type: "hello"; client_id: string; state: Snapshot }
  | { type: "state"; state: Snapshot }
  | { type: "event"; event: AgentEvent }
  | ({ type: "run" } & RunInfo)
  | {
      type: "ack";
      for: "message" | "approval" | "steer";
      verdict?: string;
      ok?: boolean;
      call_id?: string;
      error?: string;
      stream_id?: string;
      cut_offset?: number;
    }
  | { type: "error"; error: string }
  | { type: "mic"; state: MicState; error?: string; seconds?: number }
  | { type: "mic_level"; level: number }
  | { type: "transcript"; text: string }
  | { type: "pong" };

export type ClientMessage =
  | { type: "message"; text: string }
  | { type: "approval"; call_id: string; approved: boolean }
  | { type: "steer"; stream_id: string; cut_offset: number; text: string }
  | { type: "mode"; mode: Mode }
  | { type: "model"; route: string | null; pro?: boolean }
  | { type: "halt" }
  | { type: "cancel" }
  | { type: "resume" }
  | { type: "voice"; enabled: boolean }
  | { type: "record"; action: "start" | "stop" | "cancel" }
  | { type: "ping" };

export const STEER_MARKER = (note: string) => `\n[steer: ${note}]\n`;

export function codePointLength(text: string): number {
  let n = 0;
  for (const _ of text) n++;
  return n;
}
