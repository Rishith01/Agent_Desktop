import { OctagonX, PanelRight, Settings, Sparkles } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { ArtifactDrawer } from "./components/ArtifactDrawer";
import { ChatStream } from "./components/ChatStream";
import { ComposerBar } from "./components/ComposerBar";
import { SettingsVault } from "./components/SettingsVault";
import { Sidebar } from "./components/Sidebar";
import { IconButton } from "./components/ui";
import { useAgentSocket, type SocketFactory } from "./hooks/useAgentSocket";
import { api, type ModelRoute, type RunDetail } from "./lib/api";
import { hudVisible, setHudVisible } from "./lib/hud";
import { API_VERSION } from "./lib/protocol";
import { runToView } from "./lib/runView";

const SUGGESTIONS = [
  "List the files in my workspace",
  "Create notes/today.md with a short to-do list",
  "Open the browser and search for today's weather",
];

function Welcome({ onPick }: { onPick: (text: string) => void }) {
  return (
    <div className="flex flex-col items-center gap-4 pt-[12vh] text-center">
      <div className="brand-gradient flex h-12 w-12 items-center justify-center rounded-2xl">
        <Sparkles size={22} className="text-white" />
      </div>
      <h1 className="text-2xl font-semibold tracking-tight">What should I do on your PC?</h1>
      <p className="max-w-md text-[13px] text-muted">
        I work inside your OmniDesk workspace. Press Ctrl+Alt+Esc at any time to stop everything.
      </p>
      <div className="mt-2 flex flex-wrap justify-center gap-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => onPick(s)}
            className="rounded-full border border-line px-3 py-1.5 text-[12px] text-muted hover:border-brand-2/50 hover:text-ink"
          >
            {s}
          </button>
        ))}
      </div>
    </div>
  );
}

export default function App({ socketFactory }: { socketFactory?: SocketFactory }) {
  const [state, controls] = useAgentSocket(socketFactory ? { factory: socketFactory } : {});
  const [drawer, setDrawer] = useState(false);
  const [settings, setSettings] = useState(false);
  const [hud, setHud] = useState(false);
  const [routes, setRoutes] = useState<ModelRoute[]>([]);
  const [viewRun, setViewRun] = useState<RunDetail | null>(null);

  const snap = state.snapshot;
  const connected = state.connection === "open";

  useEffect(() => {
    if (!connected) return;
    api
      .models()
      .then((m) => setRoutes(m.routes))
      .catch(() => setRoutes([]));
  }, [connected, settings, snap?.pro]);

  useEffect(() => {
    void hudVisible().then(setHud);
  }, []);

  const selectRun = useCallback(async (id: string | null) => {
    if (!id) return setViewRun(null);
    try {
      setViewRun(await api.run(id));
    } catch {
      setViewRun(null);
    }
  }, []);

  const history = useMemo(() => (viewRun ? runToView(viewRun) : null), [viewRun]);

  const toggleHud = async (visible: boolean) => {
    try {
      setHud(await setHudVisible(visible));
    } catch {
      setHud(false);
    }
  };

  const connectionLabel = connected ? (snap?.busy ? "Working" : "Ready") : state.connection === "connecting" ? "Connecting…" : "Backend offline";

  return (
    <div className="flex h-full">
      <Sidebar
        connected={connected}
        refreshKey={state.runsVersion}
        selectedRun={viewRun?.id ?? null}
        onSelectRun={(id) => void selectRun(id)}
        onNewChat={() => {
          setViewRun(null);
          controls.clearView();
        }}
        onRunDeleted={(id) => {
          if (id === viewRun?.id) setViewRun(null);
          controls.forgetRun(id);
        }}
      />
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-12 shrink-0 items-center gap-2 border-b border-line/60 px-4">
          <span
            className={`h-2 w-2 rounded-full ${connected ? (snap?.busy ? "bg-auto" : "bg-autonomous") : "bg-danger"}`}
            aria-hidden
          />
          <span data-testid="connection" className="text-[12px] text-muted">
            {connectionLabel}
          </span>
          {viewRun && (
            <span className="ml-3 truncate rounded-full border border-line px-2.5 py-0.5 text-[12px] text-muted">
              Viewing past run · <button type="button" className="text-brand-2 hover:underline" onClick={() => setViewRun(null)}>back to live</button>
            </span>
          )}
          <span className="ml-auto" />
          <IconButton label="Live screen & outputs" active={drawer} onClick={() => setDrawer((v) => !v)}>
            <PanelRight size={16} />
          </IconButton>
          <IconButton label="Settings" onClick={() => setSettings(true)}>
            <Settings size={16} />
          </IconButton>
          <button
            type="button"
            onClick={() => controls.halt()}
            disabled={!connected}
            aria-label="Emergency stop"
            title="Emergency stop (Ctrl+Alt+Esc)"
            className="ml-1 inline-flex items-center gap-1.5 rounded-lg border border-danger/50 px-2.5 py-1 text-[12px] font-medium text-danger hover:bg-danger/10 disabled:opacity-40"
          >
            <OctagonX size={14} /> Stop
          </button>
        </header>

        {snap && (snap.api_version ?? 1) < API_VERSION && (
          <div role="alert" className="border-b border-manual/40 bg-manual/10 px-4 py-2 text-[12px] text-manual">
            The backend is an older version. Close OmniDesk completely (and any "python -m backend.cli serve" window), then
            open it again.
          </div>
        )}
        {history ? (
          <ChatStream items={history.items} cards={history.cards} thoughts={{}} readOnly />
        ) : (
          <ChatStream
            items={state.items}
            cards={state.cards}
            thoughts={state.thoughts}
            onDecide={controls.approve}
            onSteer={controls.steer}
            empty={<Welcome onPick={(t) => connected && controls.sendMessage(t)} />}
          />
        )}

        <ComposerBar
          mode={snap?.mode ?? "auto"}
          busy={!!snap?.busy}
          halted={!!snap?.halted}
          connected={connected}
          routes={routes}
          model={snap?.model ?? null}
          pro={!!snap?.pro}
          mic={state.mic}
          micAvailable={!!snap?.mic_available}
          tokens={state.usage.tokens}
          costUsd={state.usage.costUsd}
          onSend={(text) => {
            setViewRun(null);
            return controls.sendMessage(text);
          }}
          onMode={controls.setMode}
          onModel={(route) => controls.setModel(route)}
          onRecord={controls.record}
          onStop={controls.halt}
          onResume={controls.resume}
        />
      </main>
      {drawer && <ArtifactDrawer cards={state.cards} onClose={() => setDrawer(false)} />}
      <SettingsVault
        open={settings}
        onClose={() => setSettings(false)}
        pro={!!snap?.pro}
        onPro={(enabled) => controls.setModel(snap?.model ?? null, enabled)}
        hudVisible={hud}
        onHud={(v) => void toggleHud(v)}
        voice={snap?.voice ?? { enabled: false, available: false, error: null }}
        onVoice={controls.setVoice}
      />
    </div>
  );
}
