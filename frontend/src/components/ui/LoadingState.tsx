import { Loader2 } from "lucide-react";

interface LoadingStateProps {
  message?: string;
}

export function LoadingState({ message = "Loading local scientific records…" }: LoadingStateProps) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex flex-col items-center justify-center rounded-2xl border border-sage-border bg-white px-6 py-16 text-center shadow-card"
    >
      <Loader2 className="h-7 w-7 animate-spin text-moss" aria-hidden="true" />
      <p className="mt-4 text-sm font-medium text-ink-muted">{message}</p>
    </div>
  );
}
