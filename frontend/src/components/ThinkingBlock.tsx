import { Brain, ChevronDown, ChevronRight, CornerDownRight } from "lucide-react";
import { useRef, useState, type MouseEvent } from "react";
import { codePointLength } from "../lib/protocol";
import type { ThoughtState } from "../lib/store";

export function utf16OffsetAt(container: Node, node: Node, offset: number): number {
  const range = document.createRange();
  range.setStart(container, 0);
  range.setEnd(node, offset);
  return range.toString().length;
}

function caretFromPoint(x: number, y: number): { node: Node; offset: number } | null {
  const doc = document as Document & {
    caretPositionFromPoint?: (x: number, y: number) => { offsetNode: Node; offset: number } | null;
    caretRangeFromPoint?: (x: number, y: number) => Range | null;
  };
  const pos = doc.caretPositionFromPoint?.(x, y);
  if (pos) return { node: pos.offsetNode, offset: pos.offset };
  const range = doc.caretRangeFromPoint?.(x, y);
  return range ? { node: range.startContainer, offset: range.startOffset } : null;
}

export function ThinkingBlock({
  thought,
  onSteer,
}: {
  thought: ThoughtState;
  onSteer?: (streamId: string, cutOffset: number, text: string) => void;
}) {
  const [open, setOpen] = useState(true);
  const [cut, setCut] = useState<number | null>(null);
  const [note, setNote] = useState("");
  const textRef = useRef<HTMLDivElement>(null);
  const canSteer = thought.live && !!onSteer;

  const pick = (e: MouseEvent) => {
    if (!canSteer || !textRef.current) return;
    const caret = caretFromPoint(e.clientX, e.clientY);
    if (!caret || !textRef.current.contains(caret.node)) return;
    setCut(utf16OffsetAt(textRef.current, caret.node, caret.offset));
  };

  const submit = () => {
    if (cut === null || !note.trim() || !onSteer) return;
    onSteer(thought.streamId, codePointLength(thought.text.slice(0, cut)), note.trim());
    setCut(null);
    setNote("");
  };

  const kept = cut === null ? thought.text : thought.text.slice(0, cut);
  const dropped = cut === null ? "" : thought.text.slice(cut);

  return (
    <div data-testid="thinking-block" className="rounded-xl border border-line/70 bg-panel/60">
      <div className="flex items-center gap-2 px-3 py-1.5">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          className="flex items-center gap-2 text-[12px] text-muted hover:text-ink"
        >
          {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          <Brain size={13} className={thought.live ? "text-brand-2" : "text-faint"} />
          {thought.live ? "Thinking" : "Thought"}
          {thought.steers > 0 && <span className="text-manual">· steered {thought.steers}×</span>}
        </button>
        {canSteer && cut === null && open && (
          <button
            type="button"
            onClick={() => setCut(thought.text.length)}
            className="ml-auto text-[11px] text-manual hover:underline"
          >
            Steer from here
          </button>
        )}
      </div>
      {open && (
        <div className="px-3 pb-2.5">
          <div
            ref={textRef}
            data-testid="thought-text"
            onClick={pick}
            title={canSteer ? "Click a point to steer from there" : undefined}
            className={`whitespace-pre-wrap break-words text-[13px] leading-relaxed text-muted ${canSteer ? "cursor-text" : ""}`}
          >
            {kept}
            {dropped && <span className="text-faint line-through decoration-danger/60">{dropped}</span>}
          </div>
          {cut !== null && (
            <div className="mt-2 flex items-start gap-2 rounded-lg border border-manual/50 bg-manual/5 p-2">
              <CornerDownRight size={14} className="mt-1.5 shrink-0 text-manual" />
              <textarea
                autoFocus
                rows={2}
                value={note}
                aria-label="Steering note"
                placeholder="Steer from here… (thinking after this point is discarded)"
                onChange={(e) => setNote(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    submit();
                  } else if (e.key === "Escape") setCut(null);
                }}
                className="min-h-0 flex-1 resize-none bg-transparent text-[13px] text-ink outline-none placeholder:text-faint"
              />
              <div className="flex flex-col gap-1">
                <button
                  type="button"
                  onClick={submit}
                  disabled={!note.trim()}
                  className="rounded-md bg-manual px-2.5 py-1 text-[12px] font-semibold text-canvas disabled:opacity-40"
                >
                  Steer
                </button>
                <button type="button" onClick={() => setCut(null)} className="rounded-md px-2.5 py-1 text-[12px] text-muted hover:text-ink">
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
