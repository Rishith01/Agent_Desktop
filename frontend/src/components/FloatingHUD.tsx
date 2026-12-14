import { Check, OctagonX, X } from "lucide-react";
import { useAgentSocket } from "../hooks/useAgentSocket";
import { activeCard, type AgentState } from "../lib/store";
import { MODE_STYLE } from "./ui";

const VOICE_DOT: Record<string, string> = {
  listening: "bg-autonomous",
  recording: "bg-autonomous",
  thinking: "bg-brand-2",
  speaking: "bg-auto",
  idle: "bg-faint",
};

export function hudLine(state: AgentState): { text: string; tone: string } {
  const snap = state.snapshot;
  if (state.connection !== "open" || !snap) return { text: "Connecting to OmniDesk…", tone: "text-muted" };
  if (snap.halted) return { text: "Stopped", tone: "text-danger" };
  const card = activeCard(state);
  if (card?.status === "awaiting") return { text: `Approve ${card.name}?`, tone: "text-manual" };
  if (card?.status === "running") return { text: card.name, tone: "text-auto" };
  if (snap.busy) return { text: snap.goal || "Thinking…", tone: "text-ink" };
  if (state.voiceState && snap.voice.enabled) return { text: state.voiceState, tone: "text-autonomous" };
  return { text: `Idle · ${MODE_STYLE[snap.mode].label}`, tone: "text-muted" };
}

export function FloatingHUD() {
  const [state, controls] = useAgentSocket();
  const line = hudLine(state);
  const card = activeCard(state);
  const mode = state.snapshot?.mode ?? "auto";
  const voiceDot = state.snapshot?.voice.enabled ? (VOICE_DOT[state.voiceState ?? "idle"] ?? "bg-faint") : null;

  return (
    <div
      data-tauri-drag-region
      className="flex h-full w-full items-center gap-2.5 rounded-full border border-line bg-panel/95 px-3 text-[13px] shadow-lg shadow-black/40"
    >
      <span data-tauri-drag-region className={`h-2.5 w-2.5 shrink-0 rounded-full ${MODE_STYLE[mode].dot}`} title={MODE_STYLE[mode].label} />
      {voiceDot && <span className={`h-2 w-2 shrink-0 rounded-full ${voiceDot}`} title={`Voice: ${state.voiceState ?? "idle"}`} />}
      <span data-tauri-drag-region className={`min-w-0 flex-1 truncate ${line.tone}`}>
        {line.text}
      </span>
      {card?.status === "awaiting" && (
        <>
          <button
            type="button"
            aria-label="Allow"
            onClick={() => controls.approve(card.callId, true)}
            className="flex h-6 w-6 items-center justify-center rounded-full bg-manual text-canvas"
          >
            <Check size={13} />
          </button>
          <button
            type="button"
            aria-label="Deny"
            onClick={() => controls.approve(card.callId, false)}
            className="flex h-6 w-6 items-center justify-center rounded-full border border-danger/60 text-danger"
          >
            <X size={13} />
          </button>
        </>
      )}
      <button
        type="button"
        aria-label="Emergency stop"
        title="Emergency stop (Ctrl+Alt+Esc)"
        onClick={() => controls.halt()}
        className="flex h-6 w-6 items-center justify-center rounded-full text-danger hover:bg-danger/15"
      >
        <OctagonX size={15} />
      </button>
    </div>
  );
}
