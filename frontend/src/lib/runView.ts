import type { RunDetail } from "./api";
import type { ActionCardState, ChatItem } from "./store";

function parse(content: unknown): Record<string, any> | null {
  if (typeof content !== "string") return null;
  try {
    const value = JSON.parse(content);
    return value && typeof value === "object" ? value : null;
  } catch {
    return null;
  }
}

export function runToView(run: RunDetail): { items: ChatItem[]; cards: Record<string, ActionCardState> } {
  const items: ChatItem[] = [];
  const cards: Record<string, ActionCardState> = {};
  let n = 0;
  const id = () => `h${run.id}-${n++}`;

  for (const m of run.messages) {
    if (m.role === "user" && typeof m.content === "string") {
      items.push({ kind: "user", id: id(), text: m.content });
    } else if (m.role === "assistant") {
      for (const tc of m.tool_calls ?? []) {
        let args: Record<string, unknown> = {};
        try {
          args = JSON.parse(tc.function?.arguments ?? "{}");
        } catch {
          args = { raw: tc.function?.arguments };
        }
        cards[tc.id] = {
          callId: tc.id,
          name: tc.function?.name ?? "tool",
          args,
          tier: -1,
          status: "done",
          summary: null,
          timeoutS: null,
          requestedAt: null,
          decidedBy: null,
          output: null,
          error: null,
          durationMs: null,
        };
        items.push({ kind: "action", id: id(), callId: tc.id });
      }
      if (typeof m.content === "string" && m.content.trim() && !(m.tool_calls ?? []).length) {
        items.push({ kind: "assistant", id: id(), text: m.content });
      }
    } else if (m.role === "tool" && cards[m.tool_call_id]) {
      const body = parse(m.content);
      const card = cards[m.tool_call_id];
      const ok = body?.ok !== false;
      cards[m.tool_call_id] = {
        ...card,
        status: ok ? (body?.output?.verified === true ? "verified" : "done") : "failed",
        output: body?.output ?? body ?? m.content,
        error: ok ? null : String(body?.error ?? "failed"),
      };
    }
  }
  if (run.error && run.status !== "completed") {
    items.push({ kind: "notice", id: id(), tone: "error", text: `Run ${run.status}: ${run.error}` });
  }
  return { items, cards };
}
