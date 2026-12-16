import { KeyRound, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api, type KeyInfo } from "../lib/api";
import { backendUrl, isTauri, setBackendUrl } from "../lib/config";
import { IconButton } from "./ui";

const LABELS: Record<string, string> = {
  gemini: "Google Gemini",
  groq: "Groq",
  openrouter: "OpenRouter",
  anthropic: "Anthropic (Claude)",
  openai: "OpenAI",
};

function KeyRow({ info, onChange }: { info: KeyInfo; onChange: () => void }) {
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      setValue("");
      onChange();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <li className="py-2.5">
      <div className="flex items-center gap-2">
        <span className="w-40 shrink-0 text-[13px] text-ink">{LABELS[info.provider] ?? info.provider}</span>
        <span className={`text-[11px] ${info.set ? "text-autonomous" : "text-faint"}`}>{info.set ? "Saved" : "Not set"}</span>
        <input
          type="password"
          autoComplete="off"
          aria-label={`${info.provider} API key`}
          placeholder={info.set ? "Replace key…" : "Paste key…"}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          className="ml-auto w-56 rounded-md border border-line bg-panel px-2 py-1 font-mono text-[12px] text-ink outline-none focus:border-brand-2/60"
        />
        <button
          type="button"
          disabled={busy || value.trim().length < 8}
          onClick={() => void run(() => api.setKey(info.provider, value.trim()))}
          className="rounded-md bg-brand-2 px-2.5 py-1 text-[12px] font-medium text-white disabled:opacity-40"
        >
          Save
        </button>
        {info.set && (
          <button
            type="button"
            disabled={busy}
            onClick={() => void run(() => api.deleteKey(info.provider))}
            className="rounded-md border border-line px-2.5 py-1 text-[12px] text-muted hover:border-danger/50 hover:text-danger"
          >
            Remove
          </button>
        )}
      </div>
      {error && <p className="mt-1 text-[11px] text-danger">{error}</p>}
    </li>
  );
}

export function SettingsVault({
  open,
  onClose,
  pro,
  onPro,
  hudVisible,
  onHud,
  voice,
  onVoice,
}: {
  open: boolean;
  onClose: () => void;
  pro: boolean;
  onPro: (enabled: boolean) => void;
  hudVisible: boolean;
  onHud: (visible: boolean) => void;
  voice: { enabled: boolean; available: boolean; error: string | null };
  onVoice: (enabled: boolean) => void;
}) {
  const [keys, setKeys] = useState<KeyInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [url, setUrl] = useState(backendUrl());

  const load = useCallback(
    () =>
      api
        .keys()
        .then((k) => {
          setKeys(k);
          setError(null);
        })
        .catch((e) => setError(e instanceof Error ? e.message : String(e))),
    [],
  );

  useEffect(() => {
    if (open) void load();
  }, [open, load]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 p-6" onMouseDown={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Settings"
        onMouseDown={(e) => e.stopPropagation()}
        className="card max-h-full w-full max-w-2xl overflow-y-auto shadow-2xl shadow-black/50"
      >
        <div className="flex items-center gap-2 border-b border-line px-5 py-3">
          <KeyRound size={16} className="text-brand-2" />
          <h2 className="text-[15px] font-semibold">Settings & API keys</h2>
          <span className="ml-auto" />
          <IconButton label="Close settings" onClick={onClose}>
            <X size={15} />
          </IconButton>
        </div>
        <div className="space-y-6 px-5 py-4">
          <section>
            <h3 className="text-[12px] font-semibold uppercase tracking-wide text-faint">API key vault</h3>
            <p className="mt-1 text-[12px] text-muted">
              Keys are stored in the Windows Credential Manager by the backend and never shown again.
            </p>
            {error && <p className="mt-2 text-[12px] text-danger">{error}</p>}
            <ul className="divide-y divide-line/60">
              {keys.map((k) => (
                <KeyRow key={k.provider} info={k} onChange={() => void load()} />
              ))}
            </ul>
          </section>
          <section className="flex items-center gap-3">
            <div className="flex-1">
              <h3 className="text-[13px] font-medium text-ink">BYOK Pro models</h3>
              <p className="text-[12px] text-muted">Let paid models (with your keys) join the failover chain.</p>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={pro}
              aria-label="BYOK Pro models"
              onClick={() => onPro(!pro)}
              className={`relative h-5 w-9 rounded-full border ${pro ? "border-brand/60 bg-brand/40" : "border-line bg-panel"}`}
            >
              <span className={`absolute top-0.5 h-3.5 w-3.5 rounded-full ${pro ? "left-4.5 bg-white" : "left-0.5 bg-faint"}`} />
            </button>
          </section>
          <section className="flex items-center gap-3">
            <div className="flex-1">
              <h3 className="text-[13px] font-medium text-ink">Hands-free voice</h3>
              <p className="text-[12px] text-muted">Say "Hey Jarvis" and talk to the agent; it answers out loud.</p>
              {voice.error && <p className="mt-1 text-[12px] text-danger">{voice.error}</p>}
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={voice.enabled}
              aria-label="Hands-free voice"
              disabled={!voice.available}
              onClick={() => onVoice(!voice.enabled)}
              className={`relative h-5 w-9 rounded-full border disabled:opacity-40 ${voice.enabled ? "border-autonomous/60 bg-autonomous/40" : "border-line bg-panel"}`}
            >
              <span className={`absolute top-0.5 h-3.5 w-3.5 rounded-full ${voice.enabled ? "left-4.5 bg-white" : "left-0.5 bg-faint"}`} />
            </button>
          </section>
          {isTauri() && (
            <section className="flex items-center gap-3">
              <div className="flex-1">
                <h3 className="text-[13px] font-medium text-ink">Floating HUD</h3>
                <p className="text-[12px] text-muted">A small always-on-top bar showing what the agent is doing.</p>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={hudVisible}
                aria-label="Floating HUD"
                onClick={() => onHud(!hudVisible)}
                className={`relative h-5 w-9 rounded-full border ${hudVisible ? "border-autonomous/60 bg-autonomous/40" : "border-line bg-panel"}`}
              >
                <span className={`absolute top-0.5 h-3.5 w-3.5 rounded-full ${hudVisible ? "left-4.5 bg-white" : "left-0.5 bg-faint"}`} />
              </button>
            </section>
          )}
          <section>
            <h3 className="text-[13px] font-medium text-ink">Backend address</h3>
            <div className="mt-2 flex gap-2">
              <input
                aria-label="Backend address"
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                className="flex-1 rounded-md border border-line bg-panel px-2 py-1 font-mono text-[12px] text-ink outline-none focus:border-brand-2/60"
              />
              <button
                type="button"
                onClick={() => {
                  setBackendUrl(url);
                  window.location.reload();
                }}
                className="rounded-md border border-line px-2.5 py-1 text-[12px] text-muted hover:text-ink"
              >
                Apply
              </button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
