import { Monitor, Pause, Play, RefreshCw, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import type { ActionCardState } from "../lib/store";
import { IconButton, STATUS_STYLE, Chip, formatJson } from "./ui";

type Tab = "screen" | "outputs";

function LiveScreen({ visible }: { visible: boolean }) {
  const [src, setSrc] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [live, setLive] = useState(true);
  const [tick, setTick] = useState(0);
  const current = useRef<string | null>(null);

  useEffect(
    () => () => {
      if (current.current) URL.revokeObjectURL(current.current);
    },
    [],
  );

  useEffect(() => {
    if (!visible || !live) return;
    const id = setInterval(() => setTick((t) => t + 1), 2000);
    return () => clearInterval(id);
  }, [visible, live]);

  useEffect(() => {
    if (!visible) return;
    let cancelled = false;
    fetch(api.screenUrl())
      .then(async (res) => {
        if (!res.ok) throw new Error((await res.json().catch(() => null))?.detail ?? `HTTP ${res.status}`);
        return res.blob();
      })
      .then((blob) => {
        if (cancelled) return;
        const url = URL.createObjectURL(blob);
        if (current.current) URL.revokeObjectURL(current.current);
        current.current = url;
        setSrc(url);
        setError(null);
      })
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [visible, tick]);

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2 p-3">
      <div className="flex items-center gap-1">
        <span className="text-[12px] text-muted">Primary monitor</span>
        <span className="ml-auto" />
        <IconButton label={live ? "Pause live view" : "Resume live view"} onClick={() => setLive((v) => !v)}>
          {live ? <Pause size={14} /> : <Play size={14} />}
        </IconButton>
        <IconButton label="Refresh" onClick={() => setTick((t) => t + 1)}>
          <RefreshCw size={14} />
        </IconButton>
      </div>
      {error ? (
        <p className="rounded-lg border border-line p-3 text-[12px] text-muted">Live screen unavailable: {error}</p>
      ) : src ? (
        <img src={src} alt="Live screen" className="w-full rounded-lg border border-line" />
      ) : (
        <p className="text-[12px] text-faint">Loading…</p>
      )}
    </div>
  );
}

function Outputs({ cards }: { cards: ActionCardState[] }) {
  const [selected, setSelected] = useState<string | null>(null);
  const card = cards.find((c) => c.callId === selected) ?? cards[0];
  if (!cards.length) return <p className="p-4 text-[12px] text-faint">Tool outputs from this chat show up here.</p>;
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <ul className="max-h-48 shrink-0 overflow-y-auto border-b border-line/60 p-2">
        {cards.map((c) => (
          <li key={c.callId}>
            <button
              type="button"
              onClick={() => setSelected(c.callId)}
              className={`flex w-full items-center gap-2 rounded-md px-2 py-1 text-left ${card?.callId === c.callId ? "bg-card" : "hover:bg-card/60"}`}
            >
              <span className="truncate font-mono text-[12px] text-ink">{c.name}</span>
              <Chip className={`ml-auto ${STATUS_STYLE[c.status].cls}`}>{STATUS_STYLE[c.status].label}</Chip>
            </button>
          </li>
        ))}
      </ul>
      {card && (
        <pre className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words p-3 font-mono text-[12px] text-muted">
          {card.error ?? formatJson(card.output ?? card.args, 20000)}
        </pre>
      )}
    </div>
  );
}

export function ArtifactDrawer({ cards, onClose }: { cards: Record<string, ActionCardState>; onClose: () => void }) {
  const [tab, setTab] = useState<Tab>("screen");
  const finished = useMemo(
    () => Object.values(cards).filter((c) => c.output !== null || c.error !== null).reverse(),
    [cards],
  );
  return (
    <aside className="flex h-full w-[380px] shrink-0 flex-col border-l border-line/60 bg-panel">
      <div className="flex items-center gap-1 border-b border-line/60 px-3 py-2">
        {(["screen", "outputs"] as Tab[]).map((t) => (
          <button
            key={t}
            type="button"
            onClick={() => setTab(t)}
            className={`rounded-md px-2.5 py-1 text-[12px] ${tab === t ? "bg-card text-ink" : "text-muted hover:text-ink"}`}
          >
            {t === "screen" ? (
              <span className="inline-flex items-center gap-1.5">
                <Monitor size={12} /> Live screen
              </span>
            ) : (
              `Outputs${finished.length ? ` (${finished.length})` : ""}`
            )}
          </button>
        ))}
        <span className="ml-auto" />
        <IconButton label="Close drawer" onClick={onClose}>
          <X size={14} />
        </IconButton>
      </div>
      {tab === "screen" ? <LiveScreen visible /> : <Outputs cards={finished} />}
    </aside>
  );
}
