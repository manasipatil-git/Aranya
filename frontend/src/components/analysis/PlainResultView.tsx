import { AlertTriangle, CheckCircle2, ChevronDown, HelpCircle, Info, ShieldAlert } from "lucide-react";
import { useState } from "react";

export interface AnalysisCheck {
  name: string;
  status: string;
  detail: string;
}

export interface AnalysisDetection {
  category?: string;
  label?: string;
  scientific?: string;
  confidence: number;
  start?: number;
  end?: number;
  box?: [number, number, number, number];
}

export interface AnalysisResult {
  id: string;
  filename: string;
  modality: "audio" | "image";
  verdict: string;
  engine_verdict: string;
  downgrade_reason?: string;
  explanation: string;
  possible_match: string;
  priority: string;
  next_action: string;
  elapsed_sec: number;
  duration_sec?: number;
  spectrogram_png?: string;
  spectrogram_max_hz?: number;
  preview_png?: string;
  detections: AnalysisDetection[];
  checks: AnalysisCheck[];
  notes: string[];
  quality?: {
    quality_tier?: string;
    technical_status?: string;
    quality_flags?: string[];
  };
  reference_match?: {
    closest: string;
    score_name: string;
    score: number;
    threshold: number;
    margin_vs_threshold?: number;
    top1_proto_sim?: number;
    nn_sim?: number;
    inside_bank: boolean;
    is_probability?: boolean;
    bank: string;
  };
}

interface CategoryMeta {
  title: string;
  subtitle: string;
  badgeClass: string;
  borderClass: string;
  icon: typeof CheckCircle2;
}

const DEFAULT_CATEGORY: CategoryMeta = {
  title: "Insufficient evidence",
  subtitle: "ARANYA cannot establish a reliable identification from this submission.",
  badgeClass: "bg-sage text-forest border-sage-border",
  borderClass: "border-sage-border",
  icon: HelpCircle,
};

const CATEGORY_MAP: Record<string, CategoryMeta> = {
  known_species: {
    title: "Known wildlife detected",
    subtitle: "The signal closely matches a species already in ARANYA's comparison database.",
    badgeClass: "bg-moss/15 text-forest border-moss/40",
    borderClass: "border-moss/40",
    icon: CheckCircle2,
  },
  candidate_biological_pattern: {
    title: "Possible unfamiliar wildlife pattern",
    subtitle: "Recurring pattern worth expert review — never a confirmed new species on its own.",
    badgeClass: "bg-amber-soft text-[#6D4C12] border-amber/50",
    borderClass: "border-amber/50",
    icon: AlertTriangle,
  },
  noise_or_artefact: {
    title: "Environmental noise or false detection",
    subtitle: "Evidence points to a non-wildlife trigger (such as a vehicle, person, or background noise).",
    badgeClass: "bg-rust-soft text-rust border-rust/40",
    borderClass: "border-rust/40",
    icon: ShieldAlert,
  },
  ambiguous_insufficient_evidence: DEFAULT_CATEGORY,
};

function describeFinding(r: AnalysisResult): string {
  if (r.modality === "image") {
    const animals = r.detections.filter((d) => d.category === "animal").length;
    const vehicles = r.detections.filter((d) => d.category === "vehicle").length;
    const people = r.detections.filter((d) => d.category === "person").length;
    if (animals > 0) {
      return `ARANYA detected ${animals === 1 ? "a possible animal" : `${animals} possible animals`} in this photograph. The image supports an animal detection, but the available detector cannot establish which species it is.`;
    }
    if (vehicles > 0 || people > 0) {
      const parts = [
        vehicles > 0 ? `${vehicles} vehicle${vehicles > 1 ? "s" : ""}` : "",
        people > 0 ? `${people} ${people > 1 ? "people" : "person"}` : "",
      ].filter(Boolean);
      return `ARANYA detected ${parts.join(" and ")} — a non-wildlife camera trigger rather than wild fauna.`;
    }
    return "No animal, person, or vehicle was clearly detected in this photograph. A blank detection does not prove the area is empty of wildlife.";
  }
  if (r.verdict === "known_species" && r.reference_match) {
    return `ARANYA found a strong match with ${r.reference_match.closest} in its known species comparison database.`;
  }
  if (r.detections.length > 0) {
    const top = [...r.detections].sort((a, b) => b.confidence - a.confidence)[0];
    const topLabel = top?.label ?? "unlabelled bird";
    if (r.reference_match && !r.reference_match.inside_bank) {
      return `Bird calls were heard (strongest candidate label: ${topLabel}), but the overall sound does not reliably match any bird in ARANYA's known species comparison database.`;
    }
    return `Bird calls were heard (strongest candidate label: ${topLabel}), but ARANYA cannot establish a reliable identification from this recording.`;
  }
  return "No clear bird vocalisations stood out strongly enough for a reliable identification from this recording.";
}

function describeEvidence(r: AnalysisResult): string {
  if (r.modality === "image") {
    const q = r.quality?.quality_tier ? `Image clarity was assessed as "${r.quality.quality_tier}".` : "";
    const count = r.detections.length
      ? `The wildlife detector found ${r.detections.length} bounding box${r.detections.length > 1 ? "es" : ""}.`
      : "No detection box crossed the detector's confidence floor.";
    return [count, q].filter(Boolean).join(" ");
  }
  const bits: string[] = [];
  if (r.duration_sec) bits.push(`Analysed ${r.duration_sec.toFixed(1)} seconds of audio.`);
  if (r.detections.length > 0) {
    bits.push(`Detected ${r.detections.length} sound segment${r.detections.length > 1 ? "s" : ""} above the initial listening floor.`);
  }
  if (r.reference_match) {
    bits.push(
      r.reference_match.inside_bank
        ? `Compared the recording's sound signature against ${r.reference_match.bank} and it cleared our conservative acceptance bar.`
        : `Compared the recording's sound signature against ${r.reference_match.bank} and it fell below our conservative acceptance bar.`,
    );
  }
  return bits.join(" ") || "Recording quality checks completed before comparison.";
}

function describeReliability(r: AnalysisResult): string {
  if (r.modality === "image") {
    return "Reliable for spotting whether an animal, person, or vehicle appears in frame — not reliable for naming the species. Poor focus, night lighting, or cropped edges reduce certainty.";
  }
  if (r.verdict === "known_species") {
    return "Moderately strong acoustic support, still requiring human listening for formal records. Similarity scores measure closeness to past recordings — they are not probabilities of truth.";
  }
  return "Low certainty for species naming. Background noise, brief calls, or unfamiliar relatives can lower or confuse similarity scores. Scores are never probabilities of truth.";
}

function describeUnknown(r: AnalysisResult): string {
  if (r.modality === "image") {
    const noBioclip = r.notes.some((n) => /bioclip/i.test(n));
    if (noBioclip) {
      return "The animal's exact species could not be checked because automatic photo species matching is currently turned off on this computer (low free memory). Only wildlife presence/absence boxes were computed live.";
    }
    if (r.detections.length === 0) {
      return "Whether a hidden, small, fast-moving, or distant animal was present outside the detector's view.";
    }
    return "The animal's exact species identity, health, and whether other individuals were nearby.";
  }
  return "Whether this sound comes from a species outside our 25-species Western Ghats database, a rare call variant, or overlapping background calls. One recording can never confirm a new species discovery.";
}

interface PlainResultViewProps {
  result: AnalysisResult;
  onSeekAudio?: (seconds: number) => void;
  audioUrl?: string;
}

export function PlainResultView({ result, onSeekAudio, audioUrl }: PlainResultViewProps) {
  const [showTech, setShowTech] = useState(false);
  const meta: CategoryMeta = CATEGORY_MAP[result.verdict] ?? DEFAULT_CATEGORY;
  const Icon = meta.icon;

  return (
    <div className="space-y-6" aria-live="polite">
      {/* PRIMARY PLAIN-ENGLISH VERDICT BANNER */}
      <div className={`rounded-3xl border bg-white p-6 shadow-card sm:p-8 ${meta.borderClass}`}>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0 flex-1">
            <span className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1 text-xs font-semibold ${meta.badgeClass}`}>
              <Icon className="h-3.5 w-3.5" aria-hidden="true" />
              {meta.title}
            </span>
            <h2 className="mt-4 font-serif text-3xl font-semibold leading-tight text-forest sm:text-4xl">
              {result.verdict === "ambiguous_insufficient_evidence" && result.modality === "audio"
                ? "ARANYA cannot establish a reliable identification from this recording."
                : meta.title}
            </h2>
            <p className="mt-2 max-w-2xl text-sm leading-relaxed text-ink-muted sm:text-base">
              {meta.subtitle}
            </p>
          </div>
          <span className="shrink-0 rounded-full border border-moss/30 bg-moss/10 px-3 py-1 font-mono text-[11px] font-medium text-forest">
            Live result · {result.elapsed_sec.toFixed(1)} s
          </span>
        </div>

        {/* VISUAL EVIDENCE PREVIEW */}
        {result.spectrogram_png ? (
          <div className="mt-6 overflow-hidden rounded-2xl border border-sage-border bg-forest-deep p-3">
            <img
              src={`data:image/png;base64,${result.spectrogram_png}`}
              alt="Visual sound pattern (spectrogram) of the analysed recording"
              className="h-40 w-full rounded-lg object-cover"
            />
            <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-sage/80">
              <span>0.0 s</span>
              <span>Sound frequencies (0–{Math.round((result.spectrogram_max_hz ?? 0) / 1000)} kHz)</span>
              <span>{(result.duration_sec ?? 0).toFixed(1)} s</span>
            </div>
          </div>
        ) : null}

        {result.preview_png ? (
          <div className="mt-6">
            <div className="relative inline-block max-w-full overflow-hidden rounded-2xl border border-sage-border bg-forest-deep">
              <img
                src={`data:image/png;base64,${result.preview_png}`}
                alt="Camera-trap photograph showing detected boxes"
                className="max-h-[460px] max-w-full object-contain"
              />
              {result.detections.map((d, i) =>
                d.box ? (
                  <span
                    key={i}
                    className="absolute border-2 border-amber shadow-sm"
                    style={{
                      left: `${d.box[0] * 100}%`,
                      top: `${d.box[1] * 100}%`,
                      width: `${d.box[2] * 100}%`,
                      height: `${d.box[3] * 100}%`,
                    }}
                  >
                    <span className="inline-block whitespace-nowrap bg-amber px-1.5 py-0.5 font-mono text-[11px] font-semibold text-white">
                      {d.category} ({Math.round(d.confidence * 100)}%)
                    </span>
                  </span>
                ) : null,
              )}
            </div>
            <p className="mt-2 flex items-center gap-1.5 text-xs text-ink-muted">
              <Info className="h-3.5 w-3.5 shrink-0 text-moss" aria-hidden="true" />
              MegaDetector highlights animals, people, or vehicles only — it never names an animal species.
            </p>
          </div>
        ) : null}

        {/* FIVE PLAIN-ENGLISH QUESTIONS */}
        <div className="mt-8 grid gap-4 md:grid-cols-2">
          <div className="rounded-2xl border border-sage-border bg-ivory/70 p-5 md:col-span-2">
            <p className="text-[11px] font-bold uppercase tracking-[0.14em] text-moss">
              1 · What did ARANYA find?
            </p>
            <p className="mt-2 text-sm leading-relaxed text-ink sm:text-base">
              {describeFinding(result)}
            </p>
          </div>

          <div className="rounded-2xl border border-sage-border bg-ivory/70 p-5">
            <p className="text-[11px] font-bold uppercase tracking-[0.14em] text-moss">
              2 · What evidence supports it?
            </p>
            <p className="mt-2 text-sm leading-relaxed text-ink-muted">{describeEvidence(result)}</p>
          </div>

          <div className="rounded-2xl border border-sage-border bg-ivory/70 p-5">
            <p className="text-[11px] font-bold uppercase tracking-[0.14em] text-moss">
              3 · How reliable is the finding?
            </p>
            <p className="mt-2 text-sm leading-relaxed text-ink-muted">{describeReliability(result)}</p>
          </div>

          <div className="rounded-2xl border border-sage-border bg-ivory/70 p-5">
            <p className="text-[11px] font-bold uppercase tracking-[0.14em] text-moss">
              4 · What is still unknown?
            </p>
            <p className="mt-2 text-sm leading-relaxed text-ink-muted">{describeUnknown(result)}</p>
          </div>

          <div className="rounded-2xl border border-forest/20 bg-forest p-5 text-ivory">
            <p className="text-[11px] font-bold uppercase tracking-[0.14em] text-[#F5DBAA]">
              5 · What should happen next?
            </p>
            <p className="mt-2 text-sm leading-relaxed text-ivory/95">{result.next_action}</p>
            <p className="mt-2 text-xs text-sage/75">
              Review priority: <strong className="capitalize text-white">{result.priority}</strong>
            </p>
          </div>
        </div>

        {/* PLAYABLE AUDIO SEGMENTS (IF AUDIO) */}
        {result.modality === "audio" && result.detections.length > 0 ? (
          <div className="mt-6 rounded-2xl border border-sage-border bg-ivory/50 p-5">
            <p className="text-xs font-semibold uppercase tracking-[0.12em] text-forest">
              Heard segments (click to listen)
            </p>
            <p className="mt-1 text-xs text-ink-muted">
              Labels reflect raw listening suggestions before ARANYA's conservative checks — not confirmed identifications.
            </p>
            <div className="mt-3 divide-y divide-sage-border">
              {[...result.detections]
                .sort((a, b) => b.confidence - a.confidence)
                .slice(0, 6)
                .map((d, i) => (
                  <div key={i} className="flex flex-wrap items-center justify-between gap-2 py-2.5 text-sm">
                    <div className="flex items-center gap-3">
                      {audioUrl && onSeekAudio ? (
                        <button
                          type="button"
                          onClick={() => onSeekAudio(d.start ?? 0)}
                          className="rounded-full border border-moss/35 bg-white px-3 py-1 font-mono text-xs text-forest hover:bg-sage"
                        >
                          ▶ {(d.start ?? 0).toFixed(1)}–{(d.end ?? 0).toFixed(1)} s
                        </button>
                      ) : (
                        <span className="font-mono text-xs text-ink-muted">
                          {(d.start ?? 0).toFixed(1)}–{(d.end ?? 0).toFixed(1)} s
                        </span>
                      )}
                      <span className="font-medium text-ink">{d.label}</span>
                    </div>
                    <span className="text-xs text-ink-muted">
                      Detector score: {d.confidence.toFixed(2)} (not a probability)
                    </span>
                  </div>
                ))}
            </div>
          </div>
        ) : null}

        {/* EXPANDABLE TECHNICAL DETAILS */}
        <div className="mt-6 border-t border-sage-border pt-4">
          <button
            type="button"
            aria-expanded={showTech}
            onClick={() => setShowTech((v) => !v)}
            className="flex w-full items-center justify-between rounded-xl border border-sage-border bg-ivory/70 px-4 py-3 text-left text-xs font-semibold uppercase tracking-[0.14em] text-forest hover:bg-sage/60"
          >
            <span>Technical details (scores, thresholds, checks &amp; raw notes)</span>
            <ChevronDown
              className={`h-4 w-4 transition-transform ${showTech ? "rotate-180" : ""}`}
              aria-hidden="true"
            />
          </button>

          {showTech ? (
            <div className="mt-3 space-y-4 rounded-2xl border border-sage-border bg-ivory/60 p-5 text-xs text-ink">
              <div className="grid gap-2 sm:grid-cols-2">
                <p><strong>Internal verdict code:</strong> <code>{result.verdict}</code></p>
                <p><strong>Original engine verdict:</strong> <code>{result.engine_verdict}</code></p>
                <p><strong>Submission file:</strong> <code>{result.filename}</code></p>
                <p><strong>Elapsed time:</strong> {result.elapsed_sec.toFixed(2)} s (in-memory only)</p>
              </div>

              {result.reference_match ? (
                <div className="rounded-xl border border-sage-border bg-white p-3">
                  <p className="font-semibold text-forest">Known species comparison database</p>
                  <p className="mt-1 text-ink-muted">
                    Closest class: <strong>{result.reference_match.closest}</strong> ·{" "}
                    {result.reference_match.score_name}: <code>{result.reference_match.score.toFixed(4)}</code> vs
                    frozen threshold <code>{result.reference_match.threshold.toFixed(4)}</code> ·{" "}
                    inside bank: <code>{String(result.reference_match.inside_bank)}</code> ·{" "}
                    is_probability: <code>false</code>
                  </p>
                </div>
              ) : null}

              <div>
                <p className="font-semibold text-forest">Ordered checks</p>
                <ul className="mt-2 space-y-1.5">
                  {result.checks.map((c) => (
                    <li key={c.name} className="rounded-lg border border-sage-border/70 bg-white px-3 py-2">
                      <strong>{c.name}</strong> — <code>{c.status}</code>
                      <p className="mt-0.5 text-ink-muted">{c.detail}</p>
                    </li>
                  ))}
                </ul>
              </div>

              {result.notes.length > 0 ? (
                <div>
                  <p className="font-semibold text-forest">System notes</p>
                  <ul className="mt-1 list-disc space-y-1 pl-5 text-ink-muted">
                    {result.notes.map((n) => (
                      <li key={n}>{n}</li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
