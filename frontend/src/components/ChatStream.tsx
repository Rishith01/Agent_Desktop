import { AlertTriangle, Info, OctagonAlert, Sparkles } from "lucide-react";
import { useEffect, useRef } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ActionCardState, ChatItem, ThoughtState } from "../lib/store";
import { ActionCard } from "./ActionCard";
import { PlanCard } from "./PlanCard";
import { ThinkingBlock } from "./ThinkingBlock";

const NOTICE = {
  info: { icon: Info, cls: "border-line text-muted" },
  warn: { icon: AlertTriangle, cls: "border-manual/40 text-manual" },
  error: { icon: OctagonAlert, cls: "border-danger/40 text-danger" },
};

export function ChatStream({
  items,
  cards,
  thoughts,
  onDecide,
  onSteer,
  readOnly = false,
  empty,
}: {
  items: ChatItem[];
  cards: Record<string, ActionCardState>;
  thoughts: Record<string, ThoughtState>;
  onDecide?: (callId: string, approved: boolean) => void;
  onSteer?: (streamId: string, cutOffset: number, text: string) => void;
  readOnly?: boolean;
  empty?: React.ReactNode;
}) {
  const bottom = useRef<HTMLDivElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const lastThought = Object.values(thoughts).reduce((n, t) => n + t.text.length, 0);

  useEffect(() => {
    if (stick.current) bottom.current?.scrollIntoView?.({ block: "end" });
  }, [items.length, lastThought, cards]);

  return (
    <div
      ref={scroller}
      onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
      }}
      className="min-h-0 flex-1 overflow-y-auto"
    >
      <div className="mx-auto flex max-w-3xl flex-col gap-3 px-6 py-6">
        {items.length === 0 && empty}
        {items.map((item) => {
          switch (item.kind) {
            case "user":
              return (
                <div key={item.id} data-testid="user-message" className="flex justify-end">
                  <div className="max-w-[80%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-card px-4 py-2.5 text-[14px] text-ink">
                    {item.text}
                  </div>
                </div>
              );
            case "assistant":
              return (
                <div key={item.id} data-testid="assistant-message" className="flex gap-3">
                  <div className="brand-gradient mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-md">
                    <Sparkles size={13} className="text-white" />
                  </div>
                  <div className="markdown min-w-0 flex-1 text-[14px] leading-relaxed text-ink">
                    <Markdown remarkPlugins={[remarkGfm]}>{item.text}</Markdown>
                  </div>
                </div>
              );
            case "thought": {
              const thought = thoughts[item.streamId];
              return thought ? (
                <ThinkingBlock key={item.id} thought={readOnly ? { ...thought, live: false } : thought} onSteer={readOnly ? undefined : onSteer} />
              ) : null;
            }
            case "action": {
              const card = cards[item.callId];
              return card ? <ActionCard key={item.id} card={card} onDecide={onDecide} readOnly={readOnly} /> : null;
            }
            case "plan":
              return <PlanCard key={item.id} plan={item.plan} />;
            case "notice": {
              const n = NOTICE[item.tone];
              const Icon = n.icon;
              return (
                <div key={item.id} role="status" className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-[13px] ${n.cls}`}>
                  <Icon size={14} />
                  {item.text}
                </div>
              );
            }
          }
        })}
        <div ref={bottom} />
      </div>
    </div>
  );
}
