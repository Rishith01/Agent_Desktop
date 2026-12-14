import { ArrowUp, Mic, MicOff, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { ModelRoute } from "../lib/api";
import { MODES, type Mode } from "../lib/protocol";
import { MODE_STYLE, formatTokens } from "./ui";

export interface ComposerProps {
  mode: Mode;
  busy: boolean;
  halted: boolean;
  connected: boolean;
  routes: ModelRoute[];
  model: string | null;
  pro: boolean;
  voice: { enabled: boolean; available: boolean; error: string | null };
  voiceState: string | null;
  tokens: number;
  costUsd: number;
  onSend: (text: string) => boolean;
  onMode: (mode: Mode) => void;
  onModel: (route: string | null) => void;
  onVoice: (enabled: boolean) => void;
  onStop: () => void;
  onResume: () => void;
}

export function ModePill({ mode, onMode }: { mode: Mode; onMode: (m: Mode) => void }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", close);
    return () => window.removeEventListener("pointerdown", close);
  }, [open]);
  const s = MODE_STYLE[mode];
  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        aria-label={`Mode: ${s.label}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[12px] font-medium ${s.bg} ${s.text}`}
      >
        <span className={`h-1.5 w-1.5 rounded-full ${s.dot}`} />
        {s.label}
      </button>
      {open && (
        <div role="menu" className="card absolute bottom-9 left-0 z-20 w-64 p-1 shadow-xl shadow-black/40">
          {MODES.map((m) => {
            const ms = MODE_STYLE[m];
            return (
              <button
                key={m}
                role="menuitemradio"
                aria-checked={m === mode}
                type="button"
                onClick={() => {
                  onMode(m);
                  setOpen(false);
                }}
                className={`flex w-full items-start gap-2 rounded-lg px-2.5 py-2 text-left hover:bg-panel ${m === mode ? "bg-panel" : ""}`}
              >
                <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${ms.dot}`} />
                <span>
                  <span className={`block text-[13px] font-medium ${ms.text}`}>{ms.label}</span>
                  <span className="block text-[11px] text-muted">{ms.hint}</span>
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function ComposerBar(props: ComposerProps) {
  const [text, setText] = useState("");
  const area = useRef<HTMLTextAreaElement>(null);
  const { busy, halted, connected, voice } = props;

  useEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [text]);

  const send = () => {
    const value = text.trim();
    if (!value || busy || halted || !connected) return;
    if (props.onSend(value)) setText("");
  };

  const voiceTitle = voice.error ? `Voice: ${voice.error}` : voice.enabled ? `Voice on${props.voiceState ? ` (${props.voiceState})` : ""}` : "Voice off";

  return (
    <div className="border-t border-line/60 bg-canvas px-6 pb-4 pt-3">
      <div className="mx-auto max-w-3xl">
        {halted && (
          <div className="mb-2 flex items-center justify-between rounded-lg border border-danger/40 bg-danger/10 px-3 py-2 text-[13px] text-danger">
            The agent is stopped.
            <button type="button" onClick={props.onResume} className="rounded-md border border-danger/50 px-2 py-0.5 text-[12px] hover:bg-danger/15">
              Resume
            </button>
          </div>
        )}
        <div className="card focus-within:border-brand-2/60">
          <textarea
            ref={area}
            rows={1}
            value={text}
            aria-label="Message"
            placeholder={connected ? "Ask OmniDesk to do something on your PC…" : "Waiting for the backend…"}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                send();
              }
            }}
            className="block max-h-[200px] w-full resize-none bg-transparent px-4 pt-3 text-[14px] text-ink outline-none placeholder:text-faint"
          />
          <div className="flex items-center gap-2 px-2.5 pb-2.5 pt-1">
            <ModePill mode={props.mode} onMode={props.onMode} />
            <select
              aria-label="Model"
              value={props.model ?? ""}
              onChange={(e) => props.onModel(e.target.value || null)}
              className="max-w-52 rounded-full border border-line bg-panel px-2.5 py-1 text-[12px] text-muted outline-none hover:text-ink"
            >
              <option value="">Default (free failover)</option>
              {props.routes.map((r) => (
                <option key={r.name} value={r.name} disabled={!r.has_key}>
                  {`${r.tier === "byok" ? "[BYOK Pro]" : "[Free]"} ${r.name}${r.has_key ? "" : " (no key)"}`}
                </option>
              ))}
            </select>
            <button
              type="button"
              aria-label={voice.enabled ? "Turn voice off" : "Turn voice on"}
              aria-pressed={voice.enabled}
              title={voiceTitle}
              disabled={!voice.available || !connected}
              onClick={() => props.onVoice(!voice.enabled)}
              className={`inline-flex h-7 w-7 items-center justify-center rounded-full border disabled:opacity-40 ${
                voice.enabled
                  ? "border-autonomous/50 bg-autonomous/15 text-autonomous"
                  : voice.error
                    ? "border-danger/40 text-danger"
                    : "border-line text-muted hover:text-ink"
              }`}
            >
              {voice.enabled ? <Mic size={14} /> : <MicOff size={14} />}
            </button>
            <span
              data-testid="token-meter"
              title="Tokens and cost this session"
              className="ml-auto font-mono text-[11px] text-faint"
            >
              {formatTokens(props.tokens)} tok · ${props.costUsd.toFixed(4)}
            </span>
            {busy ? (
              <button
                type="button"
                aria-label="Stop"
                onClick={props.onStop}
                className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-danger text-white hover:brightness-110"
              >
                <Square size={12} fill="currentColor" />
              </button>
            ) : (
              <button
                type="button"
                aria-label="Send"
                onClick={send}
                disabled={!text.trim() || halted || !connected}
                className="brand-gradient inline-flex h-8 w-8 items-center justify-center rounded-full text-white disabled:opacity-35"
              >
                <ArrowUp size={16} />
              </button>
            )}
          </div>
        </div>
        {props.pro && <p className="mt-1.5 text-center text-[11px] text-faint">BYOK Pro is on: paid models may be used if free ones fail.</p>}
      </div>
    </div>
  );
}
