import type { SocketLike } from "../hooks/useAgentSocket";
import type { AgentEvent, ServerMessage, Snapshot } from "../lib/protocol";

export function snapshot(overrides: Partial<Snapshot> = {}): Snapshot {
  return {
    mode: "auto",
    halted: false,
    halt_reason: null,
    busy: false,
    goal: "",
    session_id: "s1",
    pro: false,
    model: null,
    voice: { enabled: false, available: true, error: null },
    usage: { tokens: 0, cost_usd: 0, calls: 0 },
    pending: [],
    last_run: null,
    ...overrides,
  };
}

let seq = 0;
export function event(type: AgentEvent["type"], payload: Record<string, any>, correlation_id: string | null = null): AgentEvent {
  seq += 1;
  return {
    id: `e${seq}`,
    type,
    source: "core",
    session_id: "s1",
    correlation_id,
    timestamp: new Date(0).toISOString(),
    payload,
  };
}

export const call = (id = "c1", name = "files_write", risk_tier = 1) => ({
  id,
  name,
  arguments: { path: "hello.txt", content: "hi" },
  risk_tier,
});

export class MockSocket implements SocketLike {
  static instances: MockSocket[] = [];
  readyState = 0;
  sent: any[] = [];
  onopen: ((ev: any) => void) | null = null;
  onclose: ((ev: any) => void) | null = null;
  onerror: ((ev: any) => void) | null = null;
  onmessage: ((ev: { data: any }) => void) | null = null;

  constructor(public url: string) {
    MockSocket.instances.push(this);
  }

  static get last(): MockSocket {
    return MockSocket.instances[MockSocket.instances.length - 1];
  }

  static reset() {
    MockSocket.instances = [];
  }

  open() {
    this.readyState = 1;
    this.onopen?.({});
  }

  receive(message: ServerMessage) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }

  emit(e: AgentEvent) {
    this.receive({ type: "event", event: e });
  }

  send(data: string) {
    this.sent.push(JSON.parse(data));
  }

  close() {
    if (this.readyState === 3) return;
    this.readyState = 3;
    this.onclose?.({});
  }
}

export const mockFactory = (url: string) => new MockSocket(url);
