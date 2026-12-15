import { backendUrl } from "./config";

export interface RunSummary {
  id: string;
  goal: string;
  status: string;
  steps: number;
}

export interface RunDetail {
  id: string;
  goal: string;
  status: string;
  result_text: string | null;
  error: string | null;
  messages: Array<Record<string, any>>;
}

export interface SkillInfo {
  id: string;
  goal_template: string;
  steps: number;
  uses: number;
  failures: number;
  enabled: boolean;
}

export interface McpServer {
  namespace: string;
  mounted: boolean;
  tools: Array<{ name: string; tier: number; description: string }>;
}

export interface ModelRoute {
  name: string;
  model: string;
  provider: string;
  tier: "free" | "byok";
  has_key: boolean;
  cooldown_s: number;
}

export interface ModelsInfo {
  pro: boolean;
  pinned: string | null;
  routes: ModelRoute[];
}

export interface KeyInfo {
  provider: string;
  set: boolean;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(backendUrl() + path, {
    ...init,
    headers: init?.body ? { "content-type": "application/json", ...init?.headers } : init?.headers,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* not JSON */
    }
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const api = {
  runs: () => request<RunSummary[]>("/api/runs"),
  run: (id: string) => request<RunDetail>(`/api/runs/${encodeURIComponent(id)}`),
  deleteRun: (id: string) => request<{ ok: boolean }>(`/api/runs/${encodeURIComponent(id)}`, { method: "DELETE" }),
  deleteFinishedRuns: () => request<{ deleted: number }>("/api/runs", { method: "DELETE" }),
  skills: () => request<SkillInfo[]>("/api/skills"),
  forgetSkill: (id: string) => request<{ ok: boolean }>(`/api/skills/${encodeURIComponent(id)}`, { method: "DELETE" }),
  mcp: () => request<McpServer[]>("/api/mcp"),
  toggleMcp: (ns: string, enabled: boolean) =>
    request<{ namespace: string; mounted: boolean }>(`/api/mcp/${encodeURIComponent(ns)}`, {
      method: "POST",
      body: JSON.stringify({ enabled }),
    }),
  models: () => request<ModelsInfo>("/api/models"),
  keys: () => request<KeyInfo[]>("/api/keys"),
  setKey: (provider: string, key: string) =>
    request<KeyInfo>(`/api/keys/${encodeURIComponent(provider)}`, { method: "PUT", body: JSON.stringify({ key }) }),
  deleteKey: (provider: string) =>
    request<{ set: boolean }>(`/api/keys/${encodeURIComponent(provider)}`, { method: "DELETE" }),
  screenUrl: () => `${backendUrl()}/api/screen?t=${Date.now()}`,
};
