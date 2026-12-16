import { ListChecks, ShieldCheck, Wrench, Compass } from "lucide-react";
import type { PlanInfo } from "../lib/store";

const STAGE = {
  plan: { icon: ListChecks, title: "Plan", cls: "border-line" },
  critic: { icon: ShieldCheck, title: "Plan revised by the safety review", cls: "border-manual/50" },
  repair: { icon: Wrench, title: "Plan repaired", cls: "border-auto/50" },
  explore: { icon: Compass, title: "Working step by step", cls: "border-line" },
};

export function PlanCard({ plan }: { plan: PlanInfo }) {
  const stage = STAGE[plan.stage] ?? STAGE.plan;
  const Icon = stage.icon;
  return (
    <div data-testid="plan-card" data-stage={plan.stage} className={`card px-3 py-2.5 ${stage.cls}`}>
      <div className="flex items-center gap-2 text-[12px] font-medium text-muted">
        <Icon size={14} className="text-brand-2" />
        {stage.title}
      </div>
      {plan.note && <p className="mt-1 text-[12px] text-faint">{plan.stage === "repair" ? `Because: ${plan.note}` : plan.note}</p>}
      {plan.steps.length > 0 && (
        <ol className="mt-2 space-y-1">
          {plan.steps.map((s, i) => (
            <li key={i} className="flex gap-2 text-[13px] text-ink">
              <span className="w-4 shrink-0 text-right font-mono text-[11px] leading-5 text-faint">{i + 1}</span>
              <span className="min-w-0">
                {s.instruction}
                <span className="ml-1.5 font-mono text-[11px] text-faint">{s.tool}</span>
              </span>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
