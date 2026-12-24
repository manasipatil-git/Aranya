type BadgeTone = "forest" | "sage" | "amber" | "rust" | "neutral";

interface StatusBadgeProps {
  label: string;
  tone?: BadgeTone;
}

const TONE_MAP: Record<BadgeTone, string> = {
  forest: "bg-forest text-ivory",
  sage: "bg-sage text-forest border border-sage-border",
  amber: "bg-amber-soft text-[#6D4C12] border border-amber/50",
  rust: "bg-rust-soft text-rust border border-rust/30",
  neutral: "bg-white text-ink-muted border border-sage-border",
};

export function StatusBadge({ label, tone = "sage" }: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-semibold tracking-wide ${TONE_MAP[tone]}`}
    >
      {label}
    </span>
  );
}
