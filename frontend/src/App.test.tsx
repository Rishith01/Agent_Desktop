import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "./App";
import { hudLine } from "./components/FloatingHUD";
import { initialState, reducer } from "./lib/store";
import { MockSocket, call, event, mockFactory, snapshot } from "./test/fixtures";

const ROUTES = {
  pro: false,
  pinned: null,
  routes: [{ name: "gemini-3.8-flash", model: "gemini/x", provider: "gemini", tier: "free", has_key: true, cooldown_s: 0 }],
};

beforeEach(() => {
  MockSocket.reset();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      const path = new URL(url).pathname;
      const body = path === "/api/models" ? ROUTES : [];
      return new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });
    }),
  );
});

afterEach(() => vi.unstubAllGlobals());

describe("App", () => {
  it("runs the manual approval flow end to end against a mock socket", async () => {
    render(<App socketFactory={mockFactory} />);
    const ws = MockSocket.last;
    act(() => {
      ws.open();
      ws.receive({ type: "hello", client_id: "c", state: snapshot() });
    });
    expect(screen.getByTestId("connection")).toHaveTextContent("Ready");
    await waitFor(() => expect(screen.getByText("No chats yet.")).toBeInTheDocument());
    expect(screen.queryByText(/saved skills/i)).toBeNull();
    expect(screen.queryByText(/^tools$/i)).toBeNull();

    await userEvent.click(screen.getByRole("button", { name: "Mode: Auto" }));
    await userEvent.click(screen.getByRole("menuitemradio", { name: /Manual/ }));
    expect(ws.sent.at(-1)).toEqual({ type: "mode", mode: "manual" });
    act(() => ws.receive({ type: "state", state: snapshot({ mode: "manual" }) }));
    expect(screen.getByRole("button", { name: "Mode: Manual" })).toBeInTheDocument();

    await userEvent.type(screen.getByRole("textbox", { name: "Message" }), "write hello.txt{Enter}");
    expect(ws.sent.at(-1)).toEqual({ type: "message", text: "write hello.txt" });

    const c = call();
    act(() => {
      ws.receive({ type: "state", state: snapshot({ mode: "manual", busy: true, goal: "write hello.txt" }) });
      ws.emit(event("user_input", { text: "write hello.txt" }));
      ws.emit(event("tool_call_requested", c, c.id));
      ws.emit(event("permission_requested", { call: c, mode: "manual", summary: null, timeout_s: 60 }, c.id));
    });
    expect(screen.getByTestId("user-message")).toHaveTextContent("write hello.txt");
    const card = screen.getByTestId("action-card");
    expect(card).toHaveAttribute("data-status", "awaiting");
    expect(screen.getByTestId("token-meter")).toHaveTextContent("0 tok");

    await userEvent.click(within(card).getByRole("button", { name: /allow/i }));
    expect(ws.sent.at(-1)).toEqual({ type: "approval", call_id: "c1", approved: true });

    act(() => {
      ws.emit(event("permission_granted", { call_id: "c1", decided_by: "ui" }, "c1"));
      ws.emit(event("tool_result", { call_id: "c1", ok: true, output: { verified: true }, verified: true, duration_ms: 3 }, "c1"));
      ws.emit(event("usage_recorded", { prompt_tokens: 200, completion_tokens: 40, cost_usd: 0 }));
      ws.emit(event("assistant_message", { text: "Wrote **hello.txt**." }));
    });
    expect(screen.getByText("Verified ✓")).toBeInTheDocument();
    expect(screen.getByTestId("token-meter")).toHaveTextContent("240 tok");
    expect(screen.getByTestId("assistant-message")).toHaveTextContent("Wrote hello.txt.");
    expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
  });

  it("shows the offline state and blocks sending", () => {
    render(<App socketFactory={mockFactory} />);
    act(() => MockSocket.last.close());
    expect(screen.getByTestId("connection")).toHaveTextContent("Backend offline");
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
  });

  it("opens settings with the key vault", async () => {
    render(<App socketFactory={mockFactory} />);
    act(() => {
      MockSocket.last.open();
      MockSocket.last.receive({ type: "hello", client_id: "c", state: snapshot() });
    });
    await userEvent.click(screen.getByRole("button", { name: "Settings" }));
    expect(screen.getByRole("dialog", { name: "Settings" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("switch", { name: "BYOK Pro models" }));
    expect(MockSocket.last.sent.at(-1)).toEqual({ type: "model", route: null, pro: true });
  });
});

describe("live view after deleting a chat", () => {
  it("removes only that chat's messages", async () => {
    render(<App socketFactory={mockFactory} />);
    const ws = MockSocket.last;
    act(() => {
      ws.open();
      ws.receive({ type: "hello", client_id: "c", state: snapshot() });
      ws.emit(event("user_input", { text: "first task" }));
      ws.emit(event("assistant_message", { text: "first answer" }));
      ws.receive({ type: "run", run_id: "r1", status: "completed", text: "first answer" });
      ws.emit(event("user_input", { text: "second task" }));
      ws.emit(event("assistant_message", { text: "second answer" }));
      ws.receive({ type: "run", run_id: "r2", status: "completed", text: "second answer" });
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        const path = new URL(url).pathname;
        const body =
          path === "/api/runs" && !init?.method
            ? [
                { id: "r2", goal: "second task", status: "completed", steps: 0, folder_id: null },
                { id: "r1", goal: "first task", status: "completed", steps: 0, folder_id: null },
              ]
            : path === "/api/models"
              ? ROUTES
              : init?.method === "DELETE"
                ? { ok: true }
                : [];
        return new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });
      }),
    );
    act(() => ws.receive({ type: "run", status: "completed" }));
    await userEvent.click(await screen.findByRole("button", { name: "Delete first task" }));
    expect(screen.queryByText("first answer")).toBeNull();
    expect(screen.getByText("second answer")).toBeInTheDocument();
    expect(screen.getAllByTestId("user-message")).toHaveLength(1);
  });
});

describe("HUD line", () => {
  it("summarises what the agent is doing", () => {
    let s = reducer(initialState, { type: "connection", connection: "open" });
    s = reducer(s, { type: "server", message: { type: "hello", client_id: "c", state: snapshot({ mode: "manual" }) } });
    expect(hudLine(s).text).toBe("Idle · Manual");
    s = reducer(s, { type: "server", message: { type: "state", state: snapshot({ busy: true, goal: "tidy up" }) } });
    expect(hudLine(s).text).toBe("tidy up");
    s = reducer(s, { type: "server", message: { type: "event", event: event("tool_call_requested", call("x", "files_list", 0), "x") } });
    expect(hudLine(s).text).toBe("files_list");
    s = reducer(s, {
      type: "server",
      message: { type: "event", event: event("permission_requested", { call: call("y"), timeout_s: 60 }, "y") },
    });
    expect(hudLine(s)).toEqual({ text: "Approve files_write?", tone: "text-manual" });
    s = reducer(s, { type: "server", message: { type: "state", state: snapshot({ halted: true }) } });
    expect(hudLine(s).text).toBe("Stopped");
  });
});
