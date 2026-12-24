import { AlertTriangle, ShieldAlert } from "lucide-react";
import type { ReactNode } from "react";

interface WarningBannerProps {
  tone?: "amber" | "rust";
  title: string;
  children: ReactNode;
}

export function WarningBanner({ tone = "amber", title, children }: WarningBannerProps) {
  const styles =
    tone === "rust"
      ? "border-rust/35 border-l-rust bg-rust-soft text-[#5C2117]"
      : "border-amber/45 border-l-amber bg-amber-soft text-[#5B3E0D]";
  const Icon = tone === "rust" ? ShieldAlert : AlertTriangle;

  return (
    <aside
      role="note"
      className={`flex gap-3 rounded-xl border border-l-4 px-4 py-3.5 text-sm leading-relaxed ${styles}`}
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      <div>
        <p className="font-semibold">{title}</p>
        <div className="mt-1 opacity-90">{children}</div>
      </div>
    </aside>
  );
}
