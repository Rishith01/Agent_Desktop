import { call, event, snapshot } from "../test/fixtures";
import { activeCard, initialState, reducer, type AgentState } from "./store";

const run = (actions: Parameters<typeof reducer>[1][], start: AgentState = initialState) => actions.reduce(reducer, start);
const ev = (e: ReturnType<typeof event>) => ({ type: "server" as const, message: { type: "event" as const, event: e }, now: 1000 });

describe("agent store", () => {
  it("walks a manual-mode approval to Verified with token counting", () => {
    const c = call();
    const state = run([
      { type: "server", message: { type: "hello", client_id: "x", state: snapshot({ mode: "manual" }) } },
      ev(event("user_input", { text: "write hello" })),
      ev(event("thought_chunk", { stream_id: "t1", index: 0, text: "I will " })),
      ev(event("thought_chunk", { stream_id: "t1", index: 1, text: "write it." })),
      ev(event("tool_call_requested", c, c.id)),
      ev(event("permission_requested", { call: c, mode: "manual", summary: "Write hello.txt", timeout_s: 60 }, c.id)),
    ]);
    expect(state.items.map((i) => i.kind)).toEqual(["user", "thought", "action"]);
    expect(state.thoughts.t1).toMatchObject({ text: "I will write it.", live: true });
    expect(state.cards.c1).toMatchObject({ status: "awaiting", summary: "Write hello.txt", timeoutS: 60, requestedAt: 1000 });
    expect(activeCard(state)?.callId).toBe("c1");

    const after = run(
      [
        ev(event("permission_granted", { call_id: "c1", tool: "files_write", decided_by: "ui" }, "c1")),
        ev(event("tool_result", { call_id: "c1", ok: true, output: { bytes: 2, verified: true }, verified: true, duration_ms: 4 }, "c1")),
        ev(event("usage_recorded", { provider: "ollama", model: "m", prompt_tokens: 120, completion_tokens: 30, cost_usd: 0.001 })),
        ev(event("assistant_message", { text: "Done." })),
      ],
      state,
    );
    expect(after.cards.c1).toMatchObject({ status: "verified", decidedBy: "ui", durationMs: 4 });
    expect(after.usage.tokens).toBe(150);
    expect(after.usage.costUsd).toBeCloseTo(0.001);
    expect(after.thoughts.t1.live).toBe(false);
    expect(after.items.at(-1)).toMatchObject({ kind: "assistant", text: "Done." });
  });

  it("keeps denials, ignores policy grants and separates done from verified", () => {
    const a = call("a");
    const b = call("b", "files_read", 0);
    const state = run([
      ev(event("permission_requested", { call: a, timeout_s: 60 }, "a")),
      ev(event("permission_denied", { call_id: "a", decided_by: "ui" }, "a")),
      ev(event("tool_result", { call_id: "a", ok: false, error: "permission denied", duration_ms: 0 }, "a")),
      ev(event("tool_call_requested", b, "b")),
      ev(event("permission_granted", { call_id: "b", decided_by: "policy" }, "b")),
      ev(event("tool_result", { call_id: "b", ok: true, output: "text", verified: null, duration_ms: 1 }, "b")),
    ]);
    expect(state.cards.a.status).toBe("denied");
    expect(state.cards.b).toMatchObject({ status: "done", decidedBy: null });
  });

  it("rebuilds a steered thought from the kept prefix", () => {
    const state = run([
      ev(event("thought_chunk", { stream_id: "t", index: 0, text: "Plan: delete everything" })),
      ev(event("thought_steered", { stream_id: "t", cut_offset: 13, kept_prefix: "Plan: delete ", steering_text: "temp only", strategy: "synthetic_continuation" })),
      ev(event("thought_chunk", { stream_id: "t", index: 1, text: "temp files." })),
    ]);
    expect(state.thoughts.t).toMatchObject({ text: "Plan: delete \n[steer: temp only]\ntemp files.", steers: 1 });
  });

  it("restores pending approvals from a snapshot and adopts server usage", () => {
    const c = call("p1", "shell_run", 2);
    const state = reducer(initialState, {
      type: "server",
      now: 5,
      message: {
        type: "state",
        state: snapshot({ busy: true, pending: [{ call: c, summary: null, timeout_s: 60 }], usage: { tokens: 900, cost_usd: 0.01, calls: 3 } }),
      },
    });
    expect(state.cards.p1).toMatchObject({ status: "awaiting", tier: 2, requestedAt: 5 });
    expect(state.usage).toEqual({ tokens: 900, costUsd: 0.01 });
  });

  it("turns run outcomes, acks and halts into notices", () => {
    const state = run([
      { type: "server", message: { type: "run", status: "failed", error: "model offline" } },
      { type: "server", message: { type: "ack", for: "message", verdict: "busy" } },
      { type: "server", message: { type: "ack", for: "steer", ok: false, error: "that thought has already finished" } },
      ev(event("emergency_halt", { reason: "hotkey", triggered_by: "kill_switch" })),
      { type: "server", message: { type: "run", status: "completed", text: "ok" } },
    ]);
    const notices = state.items.filter((i) => i.kind === "notice").map((i) => (i.kind === "notice" ? `${i.tone}:${i.text}` : ""));
    expect(notices).toEqual([
      "error:Run failed: model offline",
      "warn:Still working on the last task.",
      "warn:Steering failed: that thought has already finished",
      "error:Emergency stop: hotkey",
    ]);
    expect(state.runsVersion).toBe(2);
  });

  it("tracks mode changes and voice state", () => {
    const state = run([
      { type: "server", message: { type: "hello", client_id: "x", state: snapshot() } },
      ev(event("mode_changed", { previous: "auto", current: "autonomous" })),
      ev(event("voice_state", { state: "listening" })),
    ]);
    expect(state.snapshot?.mode).toBe("autonomous");
    expect(state.voiceState).toBe("listening");
  });
});

describe("mic dictation state", () => {
  it("tracks recording, levels, transcript and errors", () => {
    let s = reducer(initialState, { type: "server", message: { type: "mic", state: "recording" } });
    expect(s.mic.state).toBe("recording");
    s = reducer(s, { type: "server", message: { type: "mic_level", level: 0.5 } });
    s = reducer(s, { type: "server", message: { type: "mic_level", level: 7 } });
    expect(s.mic.levels).toHaveLength(32);
    expect(s.mic.levels.slice(-2)).toEqual([0.5, 1]);
    s = reducer(s, { type: "server", message: { type: "mic", state: "transcribing" } });
    s = reducer(s, { type: "server", message: { type: "transcript", text: "hello there" } });
    s = reducer(s, { type: "server", message: { type: "transcript", text: "again" } });
    expect(s.mic.transcript).toEqual({ text: "again", seq: 2 });
    s = reducer(s, { type: "server", message: { type: "mic", state: "error", error: "no input device" } });
    expect(s.mic).toMatchObject({ state: "error", error: "no input device" });
    s = reducer(s, { type: "server", message: { type: "mic", state: "recording" } });
    expect(s.mic.error).toBeNull();
    expect(s.mic.levels.every((l) => l === 0)).toBe(true);
  });
});

describe("plan cards", () => {
  it("adds a card for each plan, revision and repair", () => {
    const steps = [{ tool: "files_write", instruction: "Write the note", expect: "saved" }];
    const s = run([
      ev(event("user_input", { text: "note" })),
      ev(event("plan_updated", { stage: "plan", understanding: "u", note: "", steps })),
      ev(event("plan_updated", { stage: "repair", understanding: "u", note: "file missing", steps })),
    ]);
    const plans = s.items.filter((i) => i.kind === "plan");
    expect(plans).toHaveLength(2);
    expect(plans[1]).toMatchObject({ kind: "plan", plan: { stage: "repair", note: "file missing", steps } });
  });
});
