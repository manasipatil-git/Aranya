import { Info } from "lucide-react";
import { useState } from "react";

interface InfoTooltipProps {
  label: string;
  explanation: string;
}

export function InfoTooltip({ label, explanation }: InfoTooltipProps) {
  const [open, setOpen] = useState(false);

  return (
    <span className="relative inline-flex items-center align-middle">
      <button
        type="button"
        aria-label={`More information about ${label}`}
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
        onBlur={() => setOpen(false)}
        className="ml-1 inline-flex h-5 w-5 items-center justify-center rounded-full text-moss hover:bg-sage focus-visible:ring-2 focus-visible:ring-amber"
      >
        <Info className="h-3.5 w-3.5" aria-hidden="true" />
      </button>
      {open ? (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-30 mb-2 w-64 -translate-x-1/2 rounded-xl border border-sage-border bg-forest p-3 text-left text-xs font-normal leading-relaxed text-ivory shadow-card-hover"
        >
          {explanation}
        </span>
      ) : null}
    </span>
  );
}
