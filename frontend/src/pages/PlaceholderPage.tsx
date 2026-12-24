import { ArrowLeft, Compass } from "lucide-react";
import { LinkButton } from "../components/ui/Button";
import { SectionHeading } from "../components/ui/SectionHeading";
import { StatusBadge } from "../components/ui/StatusBadge";
import { WarningBanner } from "../components/ui/WarningBanner";

interface PlaceholderPageProps {
  eyebrow: string;
  title: string;
  purpose: string;
  plannedFeatures: string[];
  scientificNote: string;
}

export function PlaceholderPage({
  eyebrow,
  title,
  purpose,
  plannedFeatures,
  scientificNote,
}: PlaceholderPageProps) {
  return (
    <section className="mx-auto max-w-5xl px-4 py-16 sm:px-6 sm:py-24 lg:px-8">
      <StatusBadge label="Stage 3 Layout Placeholder · No Data Rendered Yet" tone="sage" />
      <div className="mt-6">
        <SectionHeading eyebrow={eyebrow} title={title} subtitle={purpose} />
      </div>

      <div className="mt-10 rounded-2xl border border-sage-border bg-white p-8 shadow-card">
        <div className="flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-sage text-forest">
            <Compass className="h-5 w-5" aria-hidden="true" />
          </span>
          <h3 className="font-serif text-xl font-semibold text-forest">
            Planned in upcoming UI stages
          </h3>
        </div>
        <ul className="mt-5 grid gap-3 text-base text-ink-muted sm:grid-cols-2">
          {plannedFeatures.map((feat) => (
            <li
              key={feat}
              className="rounded-xl border border-sage-border/80 bg-ivory px-4 py-3 text-sm"
            >
              {feat}
            </li>
          ))}
        </ul>
      </div>

      <div className="mt-6">
        <WarningBanner tone="amber" title="Scientific integrity safeguard">
          {scientificNote}
        </WarningBanner>
      </div>

      <div className="mt-10">
        <LinkButton to="/" variant="secondary">
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          Return Home
        </LinkButton>
      </div>
    </section>
  );
}
