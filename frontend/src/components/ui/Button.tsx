import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Link } from "react-router-dom";

type Variant = "primary" | "secondary" | "ghost" | "outline-light";

interface SharedProps {
  variant?: Variant;
  children: ReactNode;
  className?: string;
}

const VARIANT_STYLES: Record<Variant, string> = {
  primary:
    "bg-forest text-white hover:bg-moss border border-forest hover:border-moss shadow-sm",
  secondary:
    "bg-sage text-forest hover:bg-white border border-sage-border",
  ghost:
    "bg-transparent text-forest hover:bg-sage border border-transparent",
  "outline-light":
    "bg-transparent text-ivory hover:bg-white/10 border border-ivory/40",
};

const BASE_CLASSES =
  "inline-flex items-center justify-center gap-2 rounded-full px-6 py-3 text-sm font-semibold tracking-wide transition-colors duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber focus-visible:ring-offset-2";

export function Button({
  variant = "primary",
  className = "",
  children,
  ...rest
}: SharedProps & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      className={`${BASE_CLASSES} ${VARIANT_STYLES[variant]} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

export function LinkButton({
  to,
  variant = "primary",
  className = "",
  children,
}: SharedProps & { to: string }) {
  return (
    <Link to={to} className={`${BASE_CLASSES} ${VARIANT_STYLES[variant]} ${className}`}>
      {children}
    </Link>
  );
}
