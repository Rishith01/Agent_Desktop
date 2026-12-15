import { act, renderHook } from "@testing-library/react";
import { MockSocket, event, mockFactory, snapshot } from "../test/fixtures";
import { useAgentSocket } from "./useAgentSocket";

beforeEach(() => MockSocket.reset());
afterEach(() => vi.useRealTimers());

describe("useAgentSocket", () => {
  it("connects, applies server messages and sends typed commands", () => {
    const { result } = renderHook(() => useAgentSocket({ url: "ws://test/ws", factory: mockFactory }));
    expect(result.current[0].connection).toBe("connecting");
    expect(MockSocket.last.url).toBe("ws://test/ws");
    expect(result.current[1].sendMessage("too early")).toBe(false);

    act(() => MockSocket.last.open());
    expect(result.current[0].connection).toBe("open");
    act(() => MockSocket.last.receive({ type: "hello", client_id: "c", state: snapshot({ mode: "manual" }) }));
    expect(result.current[0].snapshot?.mode).toBe("manual");
    act(() => MockSocket.last.emit(event("usage_recorded", { prompt_tokens: 5, completion_tokens: 5, cost_usd: 0 })));
    expect(result.current[0].usage.tokens).toBe(10);

    const c = result.current[1];
    act(() => {
      c.sendMessage("hi");
      c.approve("call1", true);
      c.steer("s1", 4, "go left");
      c.setMode("autonomous");
      c.setModel("groq-gpt-oss");
      c.setModel(null, true);
      c.setVoice(true);
      c.halt();
      c.resume();
    });
    expect(MockSocket.last.sent).toEqual([
      { type: "message", text: "hi" },
      { type: "approval", call_id: "call1", approved: true },
      { type: "steer", stream_id: "s1", cut_offset: 4, text: "go left" },
      { type: "mode", mode: "autonomous" },
      { type: "model", route: "groq-gpt-oss" },
      { type: "model", route: null, pro: true },
      { type: "voice", enabled: true },
      { type: "halt" },
      { type: "resume" },
    ]);
  });

  it("ignores malformed frames", () => {
    const { result } = renderHook(() => useAgentSocket({ url: "ws://t", factory: mockFactory }));
    act(() => MockSocket.last.open());
    act(() => MockSocket.last.onmessage?.({ data: "not json" }));
    expect(result.current[0].items).toEqual([]);
  });

  it("reconnects with backoff after the backend drops", () => {
    vi.useFakeTimers();
    const { result, unmount } = renderHook(() =>
      useAgentSocket({ url: "ws://t", factory: mockFactory, minDelayMs: 100, maxDelayMs: 400 }),
    );
    act(() => MockSocket.last.open());
    act(() => MockSocket.last.close());
    expect(result.current[0].connection).toBe("closed");
    expect(MockSocket.instances).toHaveLength(1);

    act(() => vi.advanceTimersByTime(100));
    expect(MockSocket.instances).toHaveLength(2);
    act(() => MockSocket.last.close());
    act(() => vi.advanceTimersByTime(199));
    expect(MockSocket.instances).toHaveLength(2);
    act(() => vi.advanceTimersByTime(1));
    expect(MockSocket.instances).toHaveLength(3);
    act(() => MockSocket.last.open());
    expect(result.current[0].connection).toBe("open");

    unmount();
    expect(MockSocket.last.readyState).toBe(3);
    act(() => vi.advanceTimersByTime(5000));
    expect(MockSocket.instances).toHaveLength(3);
  });
});
