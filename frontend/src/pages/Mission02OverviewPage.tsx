import { useEffect, useState } from "react";
import { ArrowRight, AudioLines, Camera, ClipboardList, ShieldCheck } from "lucide-react";
import { Link } from "react-router-dom";
import { ErrorState } from "../components/ui/ErrorState";
import { LoadingState } from "../components/ui/LoadingState";
import { loadMission02Summary } from "../data/mission02";
import type { Mission02Summary } from "../types/mission02";

function ForestStudy() {
  return (
    <figure className="relative min-h-64 overflow-hidden border border-white/15 bg-[#D9DCCF] sm:min-h-80">
      <svg viewBox="0 0 700 440" role="img" aria-labelledby="forest-title forest-desc" className="absolute inset-0 h-full w-full">
        <title id="forest-title">A quiet forest at first light</title>
        <desc id="forest-desc">Original flat illustration of layered forest ridges fading into a pale morning sky.</desc>
        <rect width="700" height="440" fill="#D9DCCF" />
        <circle cx="531" cy="113" r="39" fill="#EEE9D8" />
        <path d="M0 266 122 146l111 118 94-91 147 132 112-124 114 106v153H0Z" fill="#B1B7A1" />
        <path d="m0 305 134-98 102 94 126-117 135 133 116-100 87 78v145H0Z" fill="#7B8762" />
        <path d="m0 349 86-87 73 86 82-111 91 121 94-109 86 112 85-94 103 103v70H0Z" fill="#46583E" />
        <path d="M0 390 76 300l73 90 82-111 91 121 94-109 86 112 85-94 103 103v28H0Z" fill="#26382A" />
        <g fill="#1A1B17">
          <path d="m61 390 33-79 34 79Zm12-43h43v8H73Zm8-21h27v8H81Z" />
          <path d="m185 390 42-100 42 100Zm15-52h55v8h-55Zm9-26h37v8h-37Z" />
          <path d="m451 390 36-88 37 88Zm12-48h48v8h-48Zm8-23h32v8h-32Z" />
          <path d="m569 390 45-107 45 107Zm15-58h60v8h-60Zm10-28h40v8h-40Z" />
        </g>
        <path d="M0 390h700v50H0Z" fill="#1A1B17" />
      </svg>
      <figcaption className="absolute bottom-0 left-0 right-0 bg-forest-deep/75 px-4 py-3 font-mono text-xs tracking-wide text-ivory">FIELD NOTES · WESTERN GHATS</figcaption>
    </figure>
  );
}

function Stat({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="border-t border-sage-border py-5">
      <p className="font-mono text-xs uppercase tracking-[0.14em] text-ink-muted">{label}</p>
      <p className="mt-2 font-serif text-4xl leading-none tracking-tight text-ink">{value}</p>
      <p className="mt-2 text-sm leading-relaxed text-ink-muted">{detail}</p>
    </div>
  );
}

export function Mission02OverviewPage() {
  const [summary, setSummary] = useState<Mission02Summary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const load = () => {
    setLoading(true);
    setError(null);
    loadMission02Summary().then(setSummary).catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "Mission 02 data could not be loaded.")).finally(() => setLoading(false));
  };
  useEffect(() => { load(); }, []);

  return (
    <div className="mx-auto max-w-7xl px-5 py-10 sm:px-8 sm:py-16">
      <p className="font-mono text-xs uppercase tracking-[0.16em] text-moss">ARANYA <span className="px-2 text-ink-muted">·</span> Mission 02</p>
      <div className="mt-7 grid items-end gap-8 lg:grid-cols-[1.05fr_0.95fr] lg:gap-12">
        <div className="pb-2">
          <p className="font-mono text-xs uppercase tracking-[0.15em] text-ink-muted">Biodiversity discovery · evidence review</p>
          <h1 className="mt-4 max-w-3xl text-5xl leading-[0.95] text-ink sm:text-6xl lg:text-7xl">Biodiversity,<br /><span className="text-ink-muted">examined with care.</span></h1>
          <p className="mt-6 max-w-xl text-base leading-relaxed text-ink-muted sm:text-lg">Independent sound and camera-trap observations move through explicit checks. An unusual embedding alone is never treated as a discovery.</p>
          <div className="mt-7 flex flex-wrap items-center gap-6">
            <Link to="/lab" className="inline-flex items-center gap-2 rounded-full bg-forest px-5 py-2.5 text-sm font-semibold text-white hover:bg-moss focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss">
              Try live Evidence Lab <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Link>
            <Link to="/mission02/falsification" className="inline-flex items-center gap-2 border-b border-moss pb-1 text-sm font-medium text-forest hover:text-moss focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss">
              Review precomputed evidence <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Link>
            <Link to="/investigate" className="inline-flex items-center gap-2 border-b border-amber pb-1 text-sm font-medium text-[#6D4C12] hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber">
              Mission 12 expedition plan (synthetic) <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Link>
          </div>
        </div>
        <ForestStudy />
      </div>

      <div className="mt-12 border-y border-sage-border py-3 font-mono text-xs uppercase tracking-[0.14em] text-ink-muted">Current final results</div>
      {loading ? <div className="py-8"><LoadingState message="Loading verified results…" /></div> : error ? <div className="py-8"><ErrorState message={error} onRetry={load} /></div> : summary ? (
        <>
          <section aria-label="Mission 02 key metrics" className="grid gap-x-8 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Records reviewed" value={String(summary.totalRecords)} detail="Observations and clusters across two independent modalities" />
            <Stat label="Audio observations" value={String(summary.observations.audio)} detail={`Quality metadata available for ${summary.audioQuality.available ?? 0}`} />
            <Stat label="Image observations" value={String(summary.observations.image)} detail={`Quality metadata unavailable for ${summary.imageQuality.not_available ?? 0}`} />
            <Stat label="Candidate patterns" value={String(summary.qualifyingCandidates)} detail="No qualifying candidate patterns; no new species discovered" />
          </section>

          <section className="mt-12 grid gap-10 border-t border-sage-border pt-8 lg:grid-cols-[1fr_0.85fr]">
            <div>
              <p className="font-mono text-xs uppercase tracking-[0.14em] text-moss">System status</p>
              <div className="mt-5 divide-y divide-sage-border">
                <div className="flex gap-4 py-4"><AudioLines className="mt-0.5 h-5 w-5 shrink-0 text-moss" aria-hidden="true" /><div><h2 className="text-base font-medium text-ink">Audio review complete</h2><p className="mt-1 text-sm leading-relaxed text-ink-muted">BirdCLEF audio observations are represented in the current final verdicts.</p></div><span className="ml-auto h-fit shrink-0 whitespace-nowrap rounded-full border border-sage-border px-2.5 py-1 font-mono text-xs text-moss">ready</span></div>
                <div className="flex gap-4 py-4"><Camera className="mt-0.5 h-5 w-5 shrink-0 text-moss" aria-hidden="true" /><div><h2 className="text-base font-medium text-ink">Image review complete</h2><p className="mt-1 text-sm leading-relaxed text-ink-muted">CCT20 contains California and US Southwest fauna, not Western Ghats fauna.</p></div><span className="ml-auto h-fit shrink-0 whitespace-nowrap rounded-full border border-sage-border px-2.5 py-1 font-mono text-xs text-moss">ready</span></div>
                <div className="flex gap-4 py-4"><ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-moss" aria-hidden="true" /><div><h2 className="text-base font-medium text-ink">Falsification checks applied</h2><p className="mt-1 text-sm leading-relaxed text-ink-muted">Six evidence checks are recorded per result; audio and image records were not linked.</p></div><span className="ml-auto h-fit shrink-0 whitespace-nowrap rounded-full border border-sage-border px-2.5 py-1 font-mono text-xs text-moss">{summary.crossModalLinks} links</span></div>
              </div>
            </div>
            <aside className="bg-forest px-6 py-7 text-ivory sm:px-8">
              <div className="flex items-center gap-3"><ClipboardList className="h-5 w-5 text-[#C9CDA8]" aria-hidden="true" /><p className="font-mono text-xs uppercase tracking-[0.14em] text-[#D9DDC4]">Investigation queue</p></div>
              <p className="mt-5 font-serif text-5xl text-white">{summary.queueCount}</p>
              <p className="mt-2 text-sm leading-relaxed text-sage/85">Rows request review; queue membership does not mean a species is new.</p>
              <div className="mt-6 grid grid-cols-2 gap-x-4 gap-y-3 border-t border-white/20 pt-5 text-sm">
                {Object.entries(summary.queuePriorities).map(([priority, count]) => <div key={priority} className="flex justify-between gap-2"><span className="capitalize text-sage/80">{priority}</span><span className="tabular-nums text-white">{count}</span></div>)}
              </div>
              <p className="mt-6 border-t border-white/20 pt-4 text-xs leading-relaxed text-sage/75">Audio and image datasets are independent. They do not corroborate each other.</p>
            </aside>
          </section>
        </>
      ) : null}
    </div>
  );
}
