import type { PartitionKey } from "../../types/aranya";

interface PartitionToggleProps {
  value: PartitionKey;
  onChange: (next: PartitionKey) => void;
}

/** Explicit CAL_OOF vs BLIND_ESTIMATE_ONLY toggle — never merges partitions. */
export function PartitionToggle({ value, onChange }: PartitionToggleProps) {
  return (
    <div
      role="group"
      aria-label="Dataset partition selector"
      className="inline-flex flex-wrap items-center gap-1 rounded-full border border-sage-border bg-sage p-1"
    >
      <button
        type="button"
        aria-pressed={value === "BLIND_ESTIMATE_ONLY"}
        onClick={() => onChange("BLIND_ESTIMATE_ONLY")}
        className={`rounded-full px-4 py-2 text-xs font-semibold tracking-wide transition-colors sm:text-sm ${
          value === "BLIND_ESTIMATE_ONLY"
            ? "bg-forest text-ivory shadow-sm"
            : "text-forest hover:bg-white/70"
        }`}
      >
        BLIND — Independent estimation
      </button>
      <button
        type="button"
        aria-pressed={value === "CAL_OOF"}
        onClick={() => onChange("CAL_OOF")}
        className={`rounded-full px-4 py-2 text-xs font-semibold tracking-wide transition-colors sm:text-sm ${
          value === "CAL_OOF"
            ? "bg-forest text-ivory shadow-sm"
            : "text-forest hover:bg-white/70"
        }`}
      >
        CAL — Validation
      </button>
    </div>
  );
}
