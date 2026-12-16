import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ActionCardState, ThoughtState } from "../lib/store";
import { ActionCard } from "./ActionCard";
import { initialState } from "../lib/store";
import { ComposerBar, type ComposerProps } from "./ComposerBar";
import { ThinkingBlock, utf16OffsetAt } from "./ThinkingBlock";

const card = (overrides: Partial<ActionCardState> = {}): ActionCardState => ({
  callId: "c1",
  name: "files_delete",
  args: { path: "old.txt" },
  tier: 2,
  status: "awaiting",
  summary: "Delete old.txt",
  timeoutS: 60,
  requestedAt: Date.now(),
  decidedBy: null,
  output: null,
  error: null,
  durationMs: null,
  ...overrides,
});

describe("ActionCard", () => {
  it("shows an amber approval card that reports the decision", async () => {
    const onDecide = vi.fn();
    render(<ActionCard card={card()} onDecide={onDecide} />);
    const el = screen.getByTestId("action-card");
    expect(el).toHaveAttribute("data-status", "awaiting");
    expect(el.className).toContain("border-manual");
    expect(screen.getByText("Needs approval")).toBeInTheDocument();
    expect(screen.getByText("Delete old.txt")).toBeInTheDocument();
    expect(screen.getByText(/auto-deny in (59|60)s/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /allow/i }));
    await userEvent.click(screen.getByRole("button", { name: /deny/i }));
    expect(onDecide.mock.calls).toEqual([
      ["c1", true],
      ["c1", false],
    ]);
  });

  it("labels verified results and hides buttons when read-only", async () => {
    const { rerender } = render(<ActionCard card={card({ status: "verified", output: { bytes: 2 }, durationMs: 12.4 })} />);
    expect(screen.getByText("Verified ✓")).toBeInTheDocument();
    expect(screen.getByText("12 ms")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /allow/i })).toBeNull();
    await userEvent.click(screen.getByRole("button", { expanded: false }));
    expect(screen.getByText(/"bytes": 2/)).toBeInTheDocument();
    rerender(<ActionCard card={card()} readOnly />);
    expect(screen.queryByRole("button", { name: /allow/i })).toBeNull();
  });
});

describe("ThinkingBlock", () => {
  const thought = (text: string, live = true): ThoughtState => ({ streamId: "s1", text, steers: 0, live });

  it("steers from the end with a code-point offset", async () => {
    const onSteer = vi.fn();
    render(<ThinkingBlock thought={thought("Use 😀 then delete")} onSteer={onSteer} />);
    await userEvent.click(screen.getByRole("button", { name: "Steer from here" }));
    const box = screen.getByRole("textbox", { name: "Steering note" });
    await userEvent.type(box, "keep the files{Enter}");
    expect(onSteer).toHaveBeenCalledWith("s1", 17, "keep the files");
    expect(screen.queryByRole("textbox", { name: "Steering note" })).toBeNull();
  });

  it("maps a click inside the text to a character offset", () => {
    const host = document.createElement("div");
    host.append("ab😀", document.createElement("span"));
    (host.lastChild as HTMLElement).append("cd");
    document.body.append(host);
    expect(utf16OffsetAt(host, host.firstChild!, 4)).toBe(4);
    expect(utf16OffsetAt(host, host.lastChild!.firstChild!, 1)).toBe(5);
    host.remove();
  });

  it("does not offer steering once the thought is finished", () => {
    render(<ThinkingBlock thought={thought("done thinking", false)} onSteer={vi.fn()} />);
    expect(screen.queryByRole("button", { name: "Steer from here" })).toBeNull();
    expect(screen.getByText("Thought")).toBeInTheDocument();
  });

  it("can cancel a steer with Escape", async () => {
    render(<ThinkingBlock thought={thought("abc")} onSteer={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Steer from here" }));
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Steering note" }), { key: "Escape" });
    expect(screen.queryByRole("textbox", { name: "Steering note" })).toBeNull();
  });
});

describe("ComposerBar", () => {
  const props = (overrides: Partial<ComposerProps> = {}): ComposerProps => ({
    mode: "auto",
    busy: false,
    halted: false,
    connected: true,
    routes: [
      { name: "gemini-3.8-flash", model: "gemini/x", provider: "gemini", tier: "free", has_key: true, cooldown_s: 0 },
      { name: "byok-claude", model: "anthropic/x", provider: "anthropic", tier: "byok", has_key: false, cooldown_s: 0 },
    ],
    model: null,
    pro: false,
    mic: initialState.mic,
    micAvailable: true,
    tokens: 12345,
    costUsd: 0.0021,
    onSend: vi.fn(() => true),
    onMode: vi.fn(),
    onModel: vi.fn(),
    onRecord: vi.fn(),
    onStop: vi.fn(),
    onResume: vi.fn(),
    ...overrides,
  });

  it("sends on Enter, keeps Shift+Enter as a newline and shows the meter", async () => {
    const p = props();
    render(<ComposerBar {...p} />);
    const box = screen.getByRole("textbox", { name: "Message" });
    await userEvent.type(box, "line one{Shift>}{Enter}{/Shift}line two{Enter}");
    expect(p.onSend).toHaveBeenCalledWith("line one\nline two");
    expect(box).toHaveValue("");
    expect(screen.getByTestId("token-meter")).toHaveTextContent("12k tok · $0.0021");
  });

  it("switches mode and model", async () => {
    const p = props();
    render(<ComposerBar {...p} />);
    await userEvent.click(screen.getByRole("button", { name: "Mode: Auto" }));
    await userEvent.click(screen.getByRole("menuitemradio", { name: /Manual/ }));
    expect(p.onMode).toHaveBeenCalledWith("manual");
    const select = screen.getByRole("combobox", { name: "Model" });
    expect(screen.getByRole("option", { name: "[BYOK Pro] byok-claude (no key)" })).toBeDisabled();
    await userEvent.selectOptions(select, "gemini-3.8-flash");
    expect(p.onModel).toHaveBeenCalledWith("gemini-3.8-flash");
  });

  it("records with a live waveform and drops the transcript into the box", async () => {
    const p = props();
    const { rerender } = render(<ComposerBar {...p} />);
    await userEvent.type(screen.getByRole("textbox", { name: "Message" }), "please");
    await userEvent.click(screen.getByRole("button", { name: "Dictate" }));
    expect(p.onRecord).toHaveBeenCalledWith("start");

    const levels = [...initialState.mic.levels.slice(2), 0.2, 1];
    rerender(<ComposerBar {...p} mic={{ ...initialState.mic, state: "recording", levels }} />);
    const bars = screen.getByTestId("mic-wave").children;
    expect(bars).toHaveLength(32);
    expect((bars[31] as HTMLElement).style.height).toBe("28px");
    expect((bars[0] as HTMLElement).style.height).toBe("4px");
    await userEvent.click(screen.getByRole("button", { name: "Stop recording" }));
    expect(p.onRecord).toHaveBeenLastCalledWith("stop");

    rerender(<ComposerBar {...p} mic={{ ...initialState.mic, state: "transcribing" }} />);
    expect(screen.getByText("Transcribing…")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Dictate" })).toBeDisabled();

    rerender(<ComposerBar {...p} mic={{ ...initialState.mic, transcript: { text: "open my notes", seq: 1 } }} />);
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("please open my notes");
    expect(p.onSend).not.toHaveBeenCalled();
  });

  it("can cancel a recording and shows mic errors", async () => {
    const p = props();
    const { rerender } = render(<ComposerBar {...p} mic={{ ...initialState.mic, state: "recording" }} />);
    await userEvent.click(screen.getByRole("button", { name: "Cancel recording" }));
    expect(p.onRecord).toHaveBeenCalledWith("cancel");
    rerender(<ComposerBar {...p} mic={{ ...initialState.mic, state: "error", error: "no input device" }} />);
    expect(screen.getByRole("button", { name: "Dictate" })).toHaveAttribute("title", "Microphone: no input device");
  });

  it("shows stop while busy and resume when halted", async () => {
    const p = props({ busy: true, halted: true });
    render(<ComposerBar {...p} />);
    await userEvent.click(screen.getByRole("button", { name: "Stop this task" }));
    await userEvent.click(screen.getByRole("button", { name: "Resume" }));
    expect(p.onStop).toHaveBeenCalled();
    expect(p.onResume).toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
  });
});

describe("PlanCard", () => {
  it("lists the steps and explains repairs", async () => {
    const { PlanCard } = await import("./PlanCard");
    render(
      <PlanCard
        plan={{
          stage: "repair",
          understanding: "",
          note: "expected to see 'banana'",
          steps: [
            { tool: "files_append", instruction: "Add banana", expect: "" },
            { tool: "files_read", instruction: "Check it", expect: "" },
          ],
        }}
      />,
    );
    expect(screen.getByText("Plan repaired")).toBeInTheDocument();
    expect(screen.getByText("Because: expected to see 'banana'")).toBeInTheDocument();
    expect(screen.getAllByRole("listitem").map((li) => li.textContent)).toEqual(["1Add bananafiles_append", "2Check itfiles_read"]);
  });
});
