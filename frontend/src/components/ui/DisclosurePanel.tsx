import { ChevronDown } from "lucide-react";
import { useState, type ReactNode } from "react";

interface DisclosurePanelProps {
  title: string;
  subtitle?: string;
  defaultOpen?: boolean;
  children: ReactNode;
}

export function DisclosurePanel({
  title,
  subtitle,
  defaultOpen = false,
  children,
}: DisclosurePanelProps) {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="rounded-2xl border border-sage-border bg-white shadow-card">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between gap-4 px-6 py-4 text-left transition-colors hover:bg-sage/40"
      >
        <div>
          <p className="text-sm font-semibold text-forest">{title}</p>
          {subtitle ? <p className="mt-0.5 text-xs text-ink-muted">{subtitle}</p> : null}
        </div>
        <ChevronDown
          className={`h-4 w-4 shrink-0 text-moss transition-transform duration-200 ${open ? "rotate-180" : ""}`}
          aria-hidden="true"
        />
      </button>
      {open ? <div className="border-t border-sage-border px-6 py-5 text-sm leading-relaxed text-ink-muted">{children}</div> : null}
    </div>
  );
}
