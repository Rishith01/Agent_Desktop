import { ChevronDown, ChevronRight, Folder, FolderInput, FolderPlus, Pencil, Plus, Sparkles, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type DragEvent, type KeyboardEvent, type PointerEvent } from "react";
import { api, type FolderInfo, type RunSummary } from "../lib/api";

const RUN_DOT: Record<string, string> = {
  completed: "bg-autonomous",
  running: "bg-auto",
  failed: "bg-danger",
  halted: "bg-manual",
};
const DRAG_TYPE = "application/x-omnidesk-run";
const SPLIT_KEY = "omnidesk.sidebar.split";
const OPEN_KEY = "omnidesk.sidebar.open";

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function writeJson(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage unavailable */
  }
}

const clamp = (v: number) => Math.round(Math.min(0.85, Math.max(0.12, v)) * 100) / 100;
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

function NameInput({ initial, label, onDone }: { initial: string; label: string; onDone: (name: string | null) => void }) {
  const [value, setValue] = useState(initial);
  const done = useRef(false);
  const finish = (name: string | null) => {
    if (done.current) return;
    done.current = true;
    onDone(name);
  };
  return (
    <input
      autoFocus
      aria-label={label}
      value={value}
      maxLength={80}
      onChange={(e) => setValue(e.target.value)}
      onKeyDown={(e) => {
        if (e.key === "Enter") finish(value.trim() || null);
        else if (e.key === "Escape") finish(null);
      }}
      onBlur={() => finish(value.trim() || null)}
      className="min-w-0 flex-1 rounded-md border border-brand-2/60 bg-canvas px-2 py-0.5 text-[13px] text-ink outline-none"
    />
  );
}

function ChatRow({
  run,
  selected,
  folders,
  indent,
  onSelect,
  onDelete,
  onMove,
}: {
  run: RunSummary;
  selected: boolean;
  folders: FolderInfo[];
  indent: boolean;
  onSelect: () => void;
  onDelete: () => void;
  onMove: (folderId: string | null) => void;
}) {
  const [menu, setMenu] = useState(false);
  const ref = useRef<HTMLLIElement>(null);

  useEffect(() => {
    if (!menu) return;
    const close = (e: globalThis.PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setMenu(false);
    };
    window.addEventListener("pointerdown", close);
    return () => window.removeEventListener("pointerdown", close);
  }, [menu]);

  return (
    <li
      ref={ref}
      draggable
      onDragStart={(e) => {
        e.dataTransfer.setData(DRAG_TYPE, run.id);
        e.dataTransfer.effectAllowed = "move";
      }}
      className={`group relative flex items-center rounded-lg ${indent ? "ml-4" : ""} ${
        selected ? "bg-card text-ink" : "text-muted hover:bg-card/60 hover:text-ink"
      }`}
    >
      <button
        type="button"
        onClick={onSelect}
        title={run.goal}
        className="flex min-w-0 flex-1 items-center gap-2 px-3 py-1.5 text-left text-[13px]"
      >
        <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${RUN_DOT[run.status] ?? "bg-faint"}`} />
        <span className="truncate">{run.goal}</span>
      </button>
      <span className={`flex shrink-0 items-center gap-1.5 pr-2 ${menu ? "" : "opacity-0 group-hover:opacity-100 focus-within:opacity-100"}`}>
        <button
          type="button"
          aria-label={`Move ${run.goal} to a folder`}
          title="Move to folder"
          aria-haspopup="menu"
          aria-expanded={menu}
          onClick={() => setMenu((v) => !v)}
          className="text-faint hover:text-ink"
        >
          <FolderInput size={13} />
        </button>
        <button
          type="button"
          aria-label={`Delete ${run.goal}`}
          title="Delete chat"
          onClick={onDelete}
          className="text-faint hover:text-danger"
        >
          <Trash2 size={13} />
        </button>
      </span>
      {menu && (
        <div role="menu" className="card absolute right-1 top-8 z-30 w-44 p-1 shadow-xl shadow-black/40">
          {run.folder_id && (
            <button
              role="menuitem"
              type="button"
              onClick={() => {
                setMenu(false);
                onMove(null);
              }}
              className="block w-full rounded-md px-2 py-1 text-left text-[12px] text-muted hover:bg-panel hover:text-ink"
            >
              Remove from folder
            </button>
          )}
          {folders
            .filter((f) => f.id !== run.folder_id)
            .map((f) => (
              <button
                key={f.id}
                role="menuitem"
                type="button"
                onClick={() => {
                  setMenu(false);
                  onMove(f.id);
                }}
                className="flex w-full items-center gap-1.5 rounded-md px-2 py-1 text-left text-[12px] text-ink hover:bg-panel"
              >
                <Folder size={12} className="shrink-0 text-faint" />
                <span className="truncate">{f.name}</span>
              </button>
            ))}
          {folders.length === 0 && <p className="px-2 py-1 text-[12px] text-faint">Create a folder first.</p>}
        </div>
      )}
    </li>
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
  onRunDeleted?: (id: string) => void;
}) {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [folders, setFolders] = useState<FolderInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [open, setOpen] = useState<Record<string, boolean>>(() => readJson(OPEN_KEY, {}));
  const [split, setSplit] = useState<number>(() => clamp(readJson(SPLIT_KEY, 0.35)));
  const [dropTarget, setDropTarget] = useState<string | null>(null);
  const area = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const load = useCallback(async () => {
    try {
      const [r, f] = await Promise.all([api.runs(), api.folders()]);
      setRuns(r);
      setFolders(f);
    } catch (e) {
      setError(message(e));
    }
  }, []);

  useEffect(() => {
    if (connected) void load();
  }, [connected, refreshKey, load]);

  useEffect(() => writeJson(OPEN_KEY, open), [open]);
  useEffect(() => writeJson(SPLIT_KEY, split), [split]);

  const removeRun = async (run: RunSummary) => {
    setRuns((all) => all.filter((r) => r.id !== run.id));
    onRunDeleted?.(run.id);
    try {
      await api.deleteRun(run.id);
      setError(null);
    } catch (e) {
      setError(`Could not delete "${run.goal}": ${message(e)}`);
      void load();
    }
  };

  const moveRun = async (runId: string, folderId: string | null) => {
    const before = runs.find((r) => r.id === runId);
    if (!before || before.folder_id === folderId) return;
    setRuns((all) => all.map((r) => (r.id === runId ? { ...r, folder_id: folderId } : r)));
    if (folderId) setOpen((o) => ({ ...o, [folderId]: true }));
    try {
      await api.moveRun(runId, folderId);
    } catch (e) {
      setError(message(e));
      void load();
    }
  };

  const createFolder = async (name: string | null) => {
    setEditing(null);
    if (!name) return;
    try {
      const folder = await api.createFolder(name);
      setFolders((all) => [...all, folder]);
      setOpen((o) => ({ ...o, [folder.id]: true }));
    } catch (e) {
      setError(message(e));
    }
  };

  const renameFolder = async (folder: FolderInfo, name: string | null) => {
    setEditing(null);
    if (!name || name === folder.name) return;
    setFolders((all) => all.map((f) => (f.id === folder.id ? { ...f, name } : f)));
    try {
      await api.renameFolder(folder.id, name);
    } catch (e) {
      setError(message(e));
      void load();
    }
  };

  const deleteFolder = async (folder: FolderInfo) => {
    setFolders((all) => all.filter((f) => f.id !== folder.id));
    setRuns((all) => all.map((r) => (r.folder_id === folder.id ? { ...r, folder_id: null } : r)));
    try {
      await api.deleteFolder(folder.id);
    } catch (e) {
      setError(message(e));
      void load();
    }
  };

  const dropProps = (target: string | null) => ({
    onDragOver: (e: DragEvent) => {
      if (!e.dataTransfer.types.includes(DRAG_TYPE)) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = "move";
      setDropTarget(target ?? "__chats");
    },
    onDragLeave: () => setDropTarget(null),
    onDrop: (e: DragEvent) => {
      e.preventDefault();
      setDropTarget(null);
      const id = e.dataTransfer.getData(DRAG_TYPE);
      if (id) void moveRun(id, target);
    },
  });

  const onSplitterMove = (e: PointerEvent) => {
    if (!dragging.current || !area.current) return;
    const box = area.current.getBoundingClientRect();
    setSplit(clamp((e.clientY - box.top) / box.height));
  };

  const onSplitterKey = (e: KeyboardEvent) => {
    if (e.key === "ArrowUp") setSplit((v) => clamp(v - 0.05));
    else if (e.key === "ArrowDown") setSplit((v) => clamp(v + 0.05));
  };

  const folderIds = new Set(folders.map((f) => f.id));
  const loose = runs.filter((r) => !r.folder_id || !folderIds.has(r.folder_id));
  const row = (run: RunSummary, indent: boolean) => (
    <ChatRow
      key={run.id}
      run={run}
      indent={indent}
      folders={folders}
      selected={selectedRun === run.id}
      onSelect={() => onSelectRun(selectedRun === run.id ? null : run.id)}
      onDelete={() => void removeRun(run)}
      onMove={(folderId) => void moveRun(run.id, folderId)}
    />
  );
  const heading = "text-[11px] font-semibold uppercase tracking-wide text-faint";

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

      <div
        ref={area}
        className="flex min-h-0 flex-1 flex-col border-t border-line/60"
        onPointerMove={onSplitterMove}
        onPointerUp={() => (dragging.current = false)}
      >
        <section aria-label="Folders" className="flex min-h-0 flex-col" style={{ height: `${split * 100}%` }}>
          <div className="flex items-center gap-1.5 px-4 pb-1 pt-2">
            <span className={heading}>Folders</span>
            <button
              type="button"
              aria-label="New folder"
              title="New folder"
              onClick={() => setEditing("__new")}
              className="ml-auto text-faint hover:text-ink"
            >
              <FolderPlus size={14} />
            </button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
            {editing === "__new" && (
              <div className="flex items-center gap-2 px-2 py-1">
                <Folder size={13} className="shrink-0 text-faint" />
                <NameInput initial="" label="Folder name" onDone={(name) => void createFolder(name)} />
              </div>
            )}
            {folders.length === 0 && editing !== "__new" && (
              <p className="px-2 py-1 text-[12px] text-faint">No folders yet. Drag chats into a folder to group them.</p>
            )}
            <ul>
              {folders.map((f) => {
                const inside = runs.filter((r) => r.folder_id === f.id);
                const expanded = !!open[f.id];
                return (
                  <li key={f.id}>
                    <div
                      {...dropProps(f.id)}
                      data-testid={`folder-${f.name}`}
                      className={`group flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-[13px] ${
                        dropTarget === f.id ? "bg-brand-2/15 ring-1 ring-brand-2/60" : "hover:bg-card/60"
                      }`}
                    >
                      {editing === f.id ? (
                        <>
                          <Folder size={13} className="shrink-0 text-faint" />
                          <NameInput initial={f.name} label="Rename folder" onDone={(name) => void renameFolder(f, name)} />
                        </>
                      ) : (
                        <>
                          <button
                            type="button"
                            aria-expanded={expanded}
                            aria-label={`${expanded ? "Collapse" : "Expand"} ${f.name}`}
                            onClick={() => setOpen((o) => ({ ...o, [f.id]: !expanded }))}
                            className="flex min-w-0 flex-1 items-center gap-1.5 text-left text-ink"
                          >
                            {expanded ? <ChevronDown size={12} className="text-faint" /> : <ChevronRight size={12} className="text-faint" />}
                            <Folder size={13} className="shrink-0 text-brand-2" />
                            <span className="truncate">{f.name}</span>
                            <span className="text-[11px] text-faint">{inside.length || ""}</span>
                          </button>
                          <span className="flex items-center gap-1.5 opacity-0 group-hover:opacity-100 focus-within:opacity-100">
                            <button type="button" aria-label={`Rename ${f.name}`} title="Rename" onClick={() => setEditing(f.id)} className="text-faint hover:text-ink">
                              <Pencil size={12} />
                            </button>
                            <button
                              type="button"
                              aria-label={`Delete folder ${f.name}`}
                              title="Delete folder (its chats move to Chats)"
                              onClick={() => void deleteFolder(f)}
                              className="text-faint hover:text-danger"
                            >
                              <Trash2 size={12} />
                            </button>
                          </span>
                        </>
                      )}
                    </div>
                    {expanded && (
                      <ul>
                        {inside.length === 0 && <li className="ml-6 px-2 py-1 text-[12px] text-faint">Empty</li>}
                        {inside.map((r) => row(r, true))}
                      </ul>
                    )}
                  </li>
                );
              })}
            </ul>
          </div>
        </section>

        <div
          role="separator"
          aria-orientation="horizontal"
          aria-label="Resize folders and chats"
          aria-valuenow={Math.round(split * 100)}
          aria-valuemin={12}
          aria-valuemax={85}
          tabIndex={0}
          onPointerDown={(e) => {
            dragging.current = true;
            (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
          }}
          onPointerUp={() => (dragging.current = false)}
          onKeyDown={onSplitterKey}
          className="group relative h-2 shrink-0 cursor-row-resize"
        >
          <div className="absolute inset-x-3 top-1/2 h-px -translate-y-1/2 bg-line group-hover:h-0.5 group-hover:bg-brand-2/70" />
        </div>

        <section
          aria-label="Chats"
          {...dropProps(null)}
          className={`flex min-h-0 flex-1 flex-col ${dropTarget === "__chats" ? "bg-brand-2/5" : ""}`}
        >
          <div className="px-4 pb-1 pt-1">
            <span className={heading}>Chats</span>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
            {runs.length === 0 && <p className="px-2 py-1 text-[12px] text-faint">No chats yet.</p>}
            <ul>{loose.map((r) => row(r, false))}</ul>
          </div>
        </section>
      </div>
      {error && <p className="border-t border-line/60 px-4 py-2 text-[11px] text-danger">{error}</p>}
    </aside>
  );
}
