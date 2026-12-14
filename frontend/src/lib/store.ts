import {
  STEER_MARKER,
  type AgentEvent,
  type Mode,
  type ServerMessage,
  type Snapshot,
  type ToolCall,
} from "./protocol";

export type CardStatus =
  | "running"
  | "awaiting"
  | "verified"
  | "done"
  | "unchanged"
  | "denied"
  | "timed_out"
  | "failed";

export interface ActionCardState {
  callId: string;
  name: string;
  args: Record<string, unknown>;
  tier: number;
  status: CardStatus;
  summary: string | null;
  timeoutS: number | null;
  requestedAt: number | null;
  decidedBy: string | null;
  output: unknown;
  error: string | null;
  durationMs: number | null;
}

export interface ThoughtState {
  streamId: string;
  text: string;
  steers: number;
  live: boolean;
}

export type Tone = "info" | "warn" | "error";

export type ChatItem =
  | { kind: "user"; id: string; text: string }
  | { kind: "assistant"; id: string; text: string }
  | { kind: "thought"; id: string; streamId: string }
  | { kind: "action"; id: string; callId: string }
  | { kind: "notice"; id: string; tone: Tone; text: string };

export type Connection = "connecting" | "open" | "closed";

export interface AgentState {
  connection: Connection;
  snapshot: Snapshot | null;
  items: ChatItem[];
  cards: Record<string, ActionCardState>;
  thoughts: Record<string, ThoughtState>;
  usage: { tokens: number; costUsd: number };
  voiceState: string | null;
  runsVersion: number;
}

export type Action =
  | { type: "connection"; connection: Connection }
  | { type: "server"; message: ServerMessage; now?: number }
  | { type: "local_notice"; tone: Tone; text: string }
  | { type: "clear" };

export const initialState: AgentState = {
  connection: "connecting",
  snapshot: null,
  items: [],
  cards: {},
  thoughts: {},
  usage: { tokens: 0, costUsd: 0 },
  voiceState: null,
  runsVersion: 0,
};

let counter = 0;
const nextId = () => `i${++counter}`;

function newCard(call: ToolCall): ActionCardState {
  return {
    callId: call.id,
    name: call.name,
    args: call.arguments ?? {},
    tier: call.risk_tier,
    status: "running",
    summary: null,
    timeoutS: null,
    requestedAt: null,
    decidedBy: null,
    output: null,
    error: null,
    durationMs: null,
  };
}

function upsertCard(
  state: AgentState,
  call: ToolCall,
  patch: Partial<ActionCardState>,
): AgentState {
  const existing = state.cards[call.id];
  const card = { ...(existing ?? newCard(call)), ...patch };
  const items = existing ? state.items : [...state.items, { kind: "action" as const, id: nextId(), callId: call.id }];
  return { ...state, items, cards: { ...state.cards, [call.id]: card } };
}

function patchCard(state: AgentState, callId: string | null | undefined, patch: Partial<ActionCardState>): AgentState {
  if (!callId || !state.cards[callId]) return state;
  return { ...state, cards: { ...state.cards, [callId]: { ...state.cards[callId], ...patch } } };
}

function notice(state: AgentState, tone: Tone, text: string): AgentState {
  return { ...state, items: [...state.items, { kind: "notice", id: nextId(), tone, text }] };
}

function endThoughts(thoughts: Record<string, ThoughtState>): Record<string, ThoughtState> {
  let changed = false;
  const out: Record<string, ThoughtState> = {};
  for (const [id, t] of Object.entries(thoughts)) {
    if (t.live) changed = true;
    out[id] = t.live ? { ...t, live: false } : t;
  }
  return changed ? out : thoughts;
}

function withSnapshot(state: AgentState, snapshot: Snapshot, now: number): AgentState {
  let next: AgentState = {
    ...state,
    snapshot,
    usage: { tokens: snapshot.usage.tokens, costUsd: snapshot.usage.cost_usd },
  };
  for (const p of snapshot.pending) {
    const card = next.cards[p.call.id];
    if (!card || card.status === "running") {
      next = upsertCard(next, p.call, {
        status: "awaiting",
        summary: p.summary,
        timeoutS: p.timeout_s,
        requestedAt: card?.requestedAt ?? now,
      });
    }
  }
  if (!snapshot.busy) next = { ...next, thoughts: endThoughts(next.thoughts) };
  return next;
}

export function applyEvent(state: AgentState, event: AgentEvent, now = Date.now()): AgentState {
  const p = event.payload ?? {};
  switch (event.type) {
    case "user_input":
      return { ...state, items: [...state.items, { kind: "user", id: nextId(), text: String(p.text ?? "") }] };
    case "assistant_message":
      return {
        ...state,
        thoughts: endThoughts(state.thoughts),
        items: [...state.items, { kind: "assistant", id: nextId(), text: String(p.text ?? "") }],
      };
    case "thought_chunk": {
      const id = String(p.stream_id);
      const existing = state.thoughts[id];
      const thought: ThoughtState = existing
        ? { ...existing, text: existing.text + String(p.text ?? ""), live: true }
        : { streamId: id, text: String(p.text ?? ""), steers: 0, live: true };
      const items = existing ? state.items : [...state.items, { kind: "thought" as const, id: nextId(), streamId: id }];
      return { ...state, items, thoughts: { ...state.thoughts, [id]: thought } };
    }
    case "thought_steered": {
      const id = String(p.stream_id);
      const existing = state.thoughts[id];
      if (!existing) return state;
      const text = String(p.kept_prefix ?? "") + STEER_MARKER(String(p.steering_text ?? ""));
      return { ...state, thoughts: { ...state.thoughts, [id]: { ...existing, text, steers: existing.steers + 1 } } };
    }
    case "tool_call_requested":
      return upsertCard(state, p as ToolCall, {});
    case "permission_requested": {
      const call = p.call as ToolCall;
      return upsertCard(state, call, {
        status: "awaiting",
        summary: p.summary ?? null,
        timeoutS: typeof p.timeout_s === "number" ? p.timeout_s : null,
        requestedAt: now,
      });
    }
    case "permission_granted":
      if (p.decided_by === "policy") return state;
      return patchCard(state, event.correlation_id, { status: "running", decidedBy: String(p.decided_by ?? "") });
    case "permission_denied":
      return patchCard(state, event.correlation_id, { status: "denied", decidedBy: String(p.decided_by ?? "") });
    case "permission_timeout":
      return patchCard(state, event.correlation_id, { status: "timed_out", decidedBy: "timeout" });
    case "tool_result": {
      const callId = String(p.call_id ?? event.correlation_id ?? "");
      const card = state.cards[callId];
      if (!card) return state;
      if (card.status === "denied" || card.status === "timed_out") {
        return patchCard(state, callId, { durationMs: p.duration_ms ?? null });
      }
      const status: CardStatus = !p.ok ? "failed" : p.verified === true || card.status === "verified" ? "verified" : "done";
      return patchCard(state, callId, {
        status,
        output: p.output ?? null,
        error: p.error ?? null,
        durationMs: p.duration_ms ?? null,
      });
    }
    case "state_verified":
      return patchCard(state, event.correlation_id, { status: "verified" });
    case "no_state_change":
      return patchCard(state, event.correlation_id, { status: "unchanged" });
    case "usage_recorded": {
      const tokens = (p.prompt_tokens ?? 0) + (p.completion_tokens ?? 0);
      return {
        ...state,
        usage: { tokens: state.usage.tokens + tokens, costUsd: state.usage.costUsd + (p.cost_usd ?? 0) },
      };
    }
    case "mode_changed":
      return state.snapshot ? { ...state, snapshot: { ...state.snapshot, mode: p.current as Mode } } : state;
    case "voice_state":
      return { ...state, voiceState: String(p.state ?? "") || null };
    case "emergency_halt":
      return notice({ ...state, thoughts: endThoughts(state.thoughts) }, "error", `Emergency stop: ${p.reason ?? "halted"}`);
    case "loop_detected":
      return notice(state, "warn", "Loop detected: the agent repeated the same action and was stopped.");
    case "budget_exceeded":
      return notice(state, "warn", "Daily budget reached.");
    case "error":
      return notice(state, p.recoverable === false ? "error" : "warn", String(p.message ?? "Something went wrong"));
    default:
      return state;
  }
}

export function reducer(state: AgentState, action: Action): AgentState {
  switch (action.type) {
    case "connection":
      return { ...state, connection: action.connection };
    case "local_notice":
      return notice(state, action.tone, action.text);
    case "clear":
      return { ...state, items: [], cards: {}, thoughts: {} };
    case "server": {
      const m = action.message;
      const now = action.now ?? Date.now();
      switch (m.type) {
        case "hello":
        case "state":
          return withSnapshot(state, m.state, now);
        case "event":
          return applyEvent(state, m.event, now);
        case "run": {
          const next = { ...state, runsVersion: state.runsVersion + 1, thoughts: endThoughts(state.thoughts) };
          if (m.status === "completed") return next;
          if (m.status === "halted") return notice(next, "warn", "Stopped.");
          return notice(next, "error", `Run ${m.status}${m.error ? `: ${m.error}` : ""}`);
        }
        case "ack":
          if (m.for === "message" && m.verdict === "busy") return notice(state, "warn", "Still working on the last task.");
          if (m.for === "message" && m.verdict === "halted") return notice(state, "warn", "The agent is stopped. Resume it first.");
          if (m.for === "steer" && m.ok === false) return notice(state, "warn", `Steering failed: ${m.error}`);
          return state;
        case "error":
          return notice(state, "error", m.error);
        default:
          return state;
      }
    }
  }
}

export function activeCard(state: AgentState): ActionCardState | null {
  const cards = Object.values(state.cards);
  return cards.find((c) => c.status === "awaiting") ?? [...cards].reverse().find((c) => c.status === "running") ?? null;
}
