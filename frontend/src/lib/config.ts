const KEY = "omnidesk.backend";
const DEFAULT = (import.meta.env.VITE_OMNIDESK_BACKEND as string | undefined) ?? "http://127.0.0.1:8765";

function read(): string {
  try {
    return localStorage.getItem(KEY) || DEFAULT;
  } catch {
    return DEFAULT;
  }
}

export function backendUrl(): string {
  return read().replace(/\/+$/, "");
}

export function setBackendUrl(url: string | null): void {
  try {
    if (url && url.trim()) localStorage.setItem(KEY, url.trim());
    else localStorage.removeItem(KEY);
  } catch {
    /* storage unavailable */
  }
}

export function socketUrl(base = backendUrl()): string {
  return base.replace(/^http/, "ws") + "/ws";
}

export const isTauri = () => typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
