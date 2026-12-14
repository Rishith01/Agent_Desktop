import type { ReactNode } from "react";
import type { Mode } from "../lib/protocol";
import type { CardStatus } from "../lib/store";

export const MODE_STYLE: Record<Mode, { label: string; text: string; bg: string; dot: string; hint: string }> = {
  manual: {
    label: "Manual",
    text: "text-manual",
    bg: "bg-manual/15 border-manual/40",
    dot: "bg-manual",
    hint: "Asks before every change",
  },
  auto: {
    label: "Auto",
    text: "text-auto",
    bg: "bg-auto/15 border-auto/40",
    dot: "bg-auto",
    hint: "Asks only for risky (tier 2) actions",
  },
  autonomous: {
    label: "Autonomous",
    text: "text-autonomous",
    bg: "bg-autonomous/15 border-autonomous/40",
    dot: "bg-autonomous",
    hint: "Runs everything inside the sandbox",
  },
};

export const STATUS_STYLE: Record<CardStatus, { label: string; cls: string }> = {
  running: { label: "Running", cls: "text-auto border-auto/40 bg-auto/10" },
  awaiting: { label: "Needs approval", cls: "text-manual border-manual/50 bg-manual/10" },
  verified: { label: "Verified ✓", cls: "text-autonomous border-autonomous/40 bg-autonomous/10" },
  done: { label: "Done", cls: "text-muted border-line bg-panel" },
  unchanged: { label: "No visible change", cls: "text-manual border-manual/40 bg-manual/10" },
  denied: { label: "Denied", cls: "text-danger border-danger/40 bg-danger/10" },
  timed_out: { label: "Timed out", cls: "text-danger border-danger/40 bg-danger/10" },
  failed: { label: "Failed", cls: "text-danger border-danger/40 bg-danger/10" },
};

export function Chip({ className = "", children, title }: { className?: string; children: ReactNode; title?: string }) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-4 ${className}`}
    >
      {children}
    </span>
  );
}

export function TierBadge({ tier }: { tier: number }) {
  if (tier < 0) return null;
  const cls =
    tier >= 2 ? "text-danger border-danger/40" : tier === 1 ? "text-manual border-manual/40" : "text-muted border-line";
  return <Chip className={`font-mono ${cls}`}>{`T${tier}`}</Chip>;
}

export function IconButton({
  label,
  onClick,
  children,
  active = false,
  className = "",
  disabled = false,
}: {
  label: string;
  onClick?: () => void;
  children: ReactNode;
  active?: boolean;
  className?: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex h-8 w-8 items-center justify-center rounded-lg border transition-colors disabled:opacity-40 ${
        active ? "border-brand-2/50 bg-brand-2/15 text-ink" : "border-transparent text-muted hover:border-line hover:bg-card hover:text-ink"
      } ${className}`}
    >
      {children}
    </button>
  );
}

export function formatTokens(n: number): string {
  if (n < 1000) return String(n);
  if (n < 1_000_000) return `${(n / 1000).toFixed(n < 10_000 ? 1 : 0)}k`;
  return `${(n / 1_000_000).toFixed(1)}M`;
}

export function formatJson(value: unknown, limit = 4000): string {
  let text: string;
  if (typeof value === "string") text = value;
  else {
    try {
      text = JSON.stringify(value, null, 2);
    } catch {
      text = String(value);
    }
  }
  return text.length > limit ? `${text.slice(0, limit)}\n… (${text.length - limit} more characters)` : text;
}
