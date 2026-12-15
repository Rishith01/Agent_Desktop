import { Check, ChevronDown, ChevronRight, History, Plug, Plus, Sparkles, Trash2, X, Zap } from "lucide-react";
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { api, type McpServer, type RunSummary, type SkillInfo } from "../lib/api";

const RUN_DOT: Record<string, string> = {
  completed: "bg-autonomous",
  running: "bg-auto",
  failed: "bg-danger",
  halted: "bg-manual",
};

const TOOL_LABELS: Record<string, string> = {
  files: "Files",
  shell: "Commands",
  browser: "Web browser",
  desktop: "Mouse & keyboard",
};

function Section({ title, icon, children, defaultOpen = true }: { title: string; icon: ReactNode; children: ReactNode; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="border-t border-line/60 px-2 py-2">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center gap-1.5 px-2 py-1 text-[11px] font-semibold uppercase tracking-wide text-faint hover:text-muted"
      >
        {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        {icon}
        {title}
      </button>
      {open && <div className="mt-1">{children}</div>}
    </section>
  );
}

export function Sidebar({
  connected,
  refreshKey,
  selectedRun,
  onSelectRun,
  onNewChat,
  onRunDeleted,
}: {
  connected: boolean;
  refreshKey: number;
  selectedRun: string | null;
  onSelectRun: (id: string | null) => void;
  onNewChat: () => void;
  onRunDeleted?: (id: string | null) => void;
}) {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [skills, setSkills] = useState<SkillInfo[]>([]);
  const [servers, setServers] = useState<McpServer[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [r, s, m] = await Promise.all([api.runs(), api.skills(), api.mcp()]);
      setRuns(r);
      setSkills(s);
      setServers(m);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    if (connected) void load();
  }, [connected, refreshKey, load]);

  const toggle = async (ns: string, enabled: boolean) => {
    setServers((all) => all.map((s) => (s.namespace === ns ? { ...s, mounted: enabled } : s)));
    try {
      const res = await api.toggleMcp(ns, enabled);
      setServers((all) => all.map((s) => (s.namespace === ns ? { ...s, mounted: res.mounted } : s)));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      void load();
    }
  };

  const removeRun = async (id: string | null) => {
    setConfirming(null);
    try {
      if (id) {
        await api.deleteRun(id);
        setRuns((all) => all.filter((r) => r.id !== id));
      } else {
        await api.deleteFinishedRuns();
        setRuns((all) => all.filter((r) => r.status === "running"));
      }
      onRunDeleted?.(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const forget = async (id: string) => {
    try {
      await api.forgetSkill(id);
      setSkills((all) => all.filter((s) => s.id !== id));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <aside className="flex h-full w-64 shrink-0 flex-col border-r border-line/60 bg-panel">
      <div className="flex items-center gap-2 px-4 py-3.5">
        <div className="brand-gradient flex h-7 w-7 items-center justify-center rounded-lg">
          <Sparkles size={15} className="text-white" />
        </div>
        <span className="text-[15px] font-semibold tracking-tight">OmniDesk</span>
      </div>
      <div className="px-3 pb-2">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center gap-2 rounded-lg border border-line bg-card px-3 py-2 text-[13px] text-ink hover:border-brand-2/50"
        >
          <Plus size={14} /> New chat
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <Section title="Sessions" icon={<History size={12} />}>
          {runs.length === 0 && <p className="px-3 py-1 text-[12px] text-faint">No runs yet.</p>}
          <ul>
            {runs.map((r) => (
              <li
                key={r.id}
                className={`group flex items-center rounded-lg ${
                  selectedRun === r.id ? "bg-card text-ink" : "text-muted hover:bg-card/60 hover:text-ink"
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelectRun(selectedRun === r.id ? null : r.id)}
                  title={r.goal}
                  className="flex min-w-0 flex-1 items-center gap-2 px-3 py-1.5 text-left text-[13px]"
                >
                  <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${RUN_DOT[r.status] ?? "bg-faint"}`} />
                  <span className="truncate">{r.goal}</span>
                </button>
                {confirming === r.id ? (
                  <span className="flex shrink-0 items-center gap-1 pr-2">
                    <button
                      type="button"
                      aria-label={`Confirm delete ${r.goal}`}
                      onClick={() => void removeRun(r.id)}
                      className="text-danger hover:brightness-125"
                    >
                      <Check size={13} />
                    </button>
                    <button type="button" aria-label="Cancel delete" onClick={() => setConfirming(null)} className="text-faint hover:text-ink">
                      <X size={13} />
                    </button>
                  </span>
                ) : (
                  <button
                    type="button"
                    aria-label={`Delete ${r.goal}`}
                    title="Delete this chat"
                    onClick={() => setConfirming(r.id)}
                    className="shrink-0 pr-2 text-faint opacity-0 hover:text-danger group-hover:opacity-100 focus:opacity-100"
                  >
                    <Trash2 size={13} />
                  </button>
                )}
              </li>
            ))}
          </ul>
          {runs.some((r) => r.status !== "running") &&
            (confirming === "*" ? (
              <div className="flex items-center gap-2 px-3 py-1 text-[11px]">
                <span className="text-danger">Delete all finished chats?</span>
                <button type="button" onClick={() => void removeRun(null)} className="text-danger underline">
                  Yes
                </button>
                <button type="button" onClick={() => setConfirming(null)} className="text-faint hover:text-ink">
                  No
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirming("*")}
                className="px-3 py-1 text-[11px] text-faint hover:text-danger"
              >
                Clear all chats
              </button>
            ))}
        </Section>
        <Section title="Saved skills" icon={<Zap size={12} />}>
          {skills.length === 0 && <p className="px-3 py-1 text-[12px] text-faint">Skills appear after successful runs.</p>}
          <ul>
            {skills.map((s) => (
              <li key={s.id} className="group flex items-center gap-2 rounded-lg px-3 py-1.5 hover:bg-card/60">
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-mono text-[12px] text-ink" title={s.goal_template}>
                    {s.goal_template}
                  </span>
                  <span className="text-[11px] text-faint">
                    {s.steps} steps · used {s.uses}×
                  </span>
                </span>
                <button
                  type="button"
                  aria-label={`Forget skill ${s.goal_template}`}
                  onClick={() => void forget(s.id)}
                  className="text-faint opacity-0 hover:text-danger group-hover:opacity-100 focus:opacity-100"
                >
                  <Trash2 size={13} />
                </button>
              </li>
            ))}
          </ul>
        </Section>
        <Section title="Tools" icon={<Plug size={12} />}>
          <p className="px-3 pb-1 text-[11px] leading-snug text-faint">
            Groups of actions the AI may use. Switch one off and the AI can't see or use it.
          </p>
          <ul>
            {servers.map((s) => (
              <li
                key={s.namespace}
                title={s.tools.map((t) => t.name).join(", ")}
                className="flex items-center gap-2 px-3 py-1.5"
              >
                <span className="flex-1 text-[13px] text-ink">
                  {TOOL_LABELS[s.namespace] ?? s.namespace}
                  <span className="ml-1.5 text-[11px] text-faint">{s.tools.length || ""}</span>
                </span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={s.mounted}
                  aria-label={`${s.namespace} tools`}
                  onClick={() => void toggle(s.namespace, !s.mounted)}
                  className={`relative h-4.5 w-8 rounded-full border transition-colors ${
                    s.mounted ? "border-auto/60 bg-auto/30" : "border-line bg-card"
                  }`}
                >
                  <span
                    className={`absolute top-0.5 h-3 w-3 rounded-full ${s.mounted ? "left-4 bg-auto" : "left-0.5 bg-faint"}`}
                  />
                </button>
              </li>
            ))}
          </ul>
        </Section>
      </div>
      {error && <p className="border-t border-line/60 px-4 py-2 text-[11px] text-danger">{error}</p>}
    </aside>
  );
}
