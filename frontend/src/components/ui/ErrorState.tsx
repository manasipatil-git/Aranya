import { AlertCircle } from "lucide-react";
import { Button } from "./Button";

interface ErrorStateProps {
  title?: string;
  message: string;
  onRetry?: () => void;
}

export function ErrorState({
  title = "Unable to load local data",
  message,
  onRetry,
}: ErrorStateProps) {
  return (
    <div
      role="alert"
      className="rounded-2xl border border-rust/30 bg-rust-soft px-6 py-10 text-center"
    >
      <AlertCircle className="mx-auto h-7 w-7 text-rust" aria-hidden="true" />
      <h3 className="mt-3 font-serif text-xl font-semibold text-rust">{title}</h3>
      <p className="mx-auto mt-2 max-w-lg text-sm leading-relaxed text-[#5C2117]">{message}</p>
      {onRetry ? (
        <div className="mt-5">
          <Button variant="primary" onClick={onRetry}>
            Retry
          </Button>
        </div>
      ) : null}
    </div>
  );
}
