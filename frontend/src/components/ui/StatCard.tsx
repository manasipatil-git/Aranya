import type { LucideIcon } from "lucide-react";

interface StatCardProps {
  label: string;
  value: string | number;
  helper?: string;
  icon?: LucideIcon;
}

export function StatCard({ label, value, helper, icon: Icon }: StatCardProps) {
  return (
    <div className="rounded-2xl border border-sage-border bg-white p-6 shadow-card transition-shadow duration-200 hover:shadow-card-hover">
      <div className="flex items-start justify-between gap-3">
        <p className="text-xs font-semibold uppercase tracking-[0.12em] text-ink-muted">
          {label}
        </p>
        {Icon ? (
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-sage text-forest">
            <Icon className="h-4 w-4" aria-hidden="true" />
          </span>
        ) : null}
      </div>
      <p className="tabular-nums mt-4 font-serif text-4xl font-semibold text-forest">
        {value}
      </p>
      {helper ? <p className="mt-2 text-sm text-ink-muted">{helper}</p> : null}
    </div>
  );
}
