import { Check, ChevronDown, ChevronRight, Loader2, ShieldAlert, Wrench, X } from "lucide-react";
import { useEffect, useState } from "react";
import type { ActionCardState } from "../lib/store";
import { Chip, STATUS_STYLE, TierBadge, formatJson } from "./ui";

export function useCountdown(requestedAt: number | null, timeoutS: number | null, active: boolean): number | null {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    setNow(Date.now());
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [active]);
  if (!active || requestedAt === null || timeoutS === null) return null;
  const elapsed = Math.max(0, now - requestedAt) / 1000;
  return Math.max(0, Math.ceil(timeoutS - elapsed));
}

export function ActionCard({
  card,
  onDecide,
  readOnly = false,
}: {
  card: ActionCardState;
  onDecide?: (callId: string, approved: boolean) => void;
  readOnly?: boolean;
}) {
  const awaiting = card.status === "awaiting";
  const [open, setOpen] = useState(false);
  const expanded = open || awaiting || card.status === "failed";
  const left = useCountdown(card.requestedAt, card.timeoutS, awaiting && !readOnly);
  const style = STATUS_STYLE[card.status];

  return (
    <div
      data-testid="action-card"
      data-status={card.status}
      className={`card overflow-hidden ${awaiting ? "border-manual/70" : ""}`}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={expanded}
        className="flex w-full items-center gap-2 px-3 py-2 text-left"
      >
        {expanded ? <ChevronDown size={14} className="text-faint" /> : <ChevronRight size={14} className="text-faint" />}
        {card.status === "running" ? (
          <Loader2 size={15} className="animate-spin text-auto" />
        ) : awaiting ? (
          <ShieldAlert size={15} className="text-manual" />
        ) : (
          <Wrench size={15} className="text-muted" />
        )}
        <span className="font-mono text-[13px] text-ink">{card.name}</span>
        <TierBadge tier={card.tier} />
        <span className="ml-auto flex items-center gap-2">
          {card.durationMs !== null && (
            <span className="font-mono text-[11px] text-faint">{Math.round(card.durationMs)} ms</span>
          )}
          <Chip className={style.cls}>{style.label}</Chip>
        </span>
      </button>

      {expanded && (
        <div className="space-y-2 border-t border-line px-3 py-2.5">
          {card.summary && <p className="text-[13px] text-ink">{card.summary}</p>}
          {Object.keys(card.args).length > 0 && (
            <pre className="max-h-48 overflow-auto rounded-lg bg-panel p-2 font-mono text-[12px] text-muted">
              {formatJson(card.args, 2000)}
            </pre>
          )}
          {card.error && <p className="font-mono text-[12px] text-danger">{card.error}</p>}
          {card.output !== null && card.output !== undefined && !awaiting && (
            <pre className="max-h-48 overflow-auto rounded-lg bg-panel p-2 font-mono text-[12px] text-muted">
              {formatJson(card.output, 2000)}
            </pre>
          )}
          {card.decidedBy && card.decidedBy !== "policy" && (
            <p className="text-[11px] text-faint">Decided by {card.decidedBy}</p>
          )}
          {awaiting && !readOnly && (
            <div className="flex items-center gap-2 pt-1">
              <button
                type="button"
                onClick={() => onDecide?.(card.callId, true)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-manual px-3 py-1.5 text-[13px] font-semibold text-canvas hover:brightness-110"
              >
                <Check size={14} /> Allow
              </button>
              <button
                type="button"
                onClick={() => onDecide?.(card.callId, false)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-danger/50 px-3 py-1.5 text-[13px] font-medium text-danger hover:bg-danger/10"
              >
                <X size={14} /> Deny
              </button>
              {left !== null && <span className="ml-auto font-mono text-[11px] text-manual">auto-deny in {left}s</span>}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
