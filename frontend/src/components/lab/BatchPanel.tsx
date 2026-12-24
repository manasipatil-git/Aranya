import { useState } from "react";

export type DemoBatchSample = {
  id: string;
  label: string;
  filename: string;
  display_name: string;
  modality: "audio" | "image";
  split_disclosure: string;
  default_session: string;
  batch_group: string | null;
};

type Group = {
  modality: string;
  files: string[];
  sessions: number;
  stable: boolean;
  persistence?: number;
  similarity: number;
  verdict: string;
  against: string[];
};

type ModalityDiag = {
  eligible: number;
  similarity: { pairs: number; min: number | null; median: number | null; mean: number | null; max: number | null; pairs_above_065: number; pairs_above_075: number };
  n_clusters: number;
  n_noise: number;
  why_no_clusters: string | null;
};

type Report = {
  groups: Group[];
  excluded: { filename: string; reason: string }[];
  diagnostics?: {
    min_batch: number;
    recommended_per_pattern: number;
    recommended_total: number;
    by_modality: Record<string, ModalityDiag>;
  };
  notes: string[];
};

type Entry = {
  key: string;
  name: string;
  modality: "audio" | "image";
  session: string;
  file?: File;
  sampleId?: string;
  status?: string;
  verdict?: string;
};

const VERDICT_LABEL: Record<string, string> = {
  known_species: "Known species",
  noise_or_artefact: "Noise or trigger",
  candidate_biological_pattern: "Worth review",
  ambiguous_insufficient_evidence: "Ambiguous",
};

/** Upload audio or photo batches, or load the 10-clip held-out audio batch, and group unfamiliar patterns. */
export function BatchPanel({
  onDone,
  demoBatch = [],
  disabled = false,
}: {
  onDone: () => void;
  demoBatch?: DemoBatchSample[];
  disabled?: boolean;
}) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [progress, setProgress] = useState("");
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState("");

  const loadDemoBatch = () => {
    setEntries(
      demoBatch.map((s) => ({
        key: s.id,
        name: s.display_name,
        modality: s.modality,
        session: s.default_session,
        sampleId: s.id,
      })),
    );
    setReport(null);
    setError("");
  };

  const run = async () => {
    setError("");
    setReport(null);
    try {
      const items: { id: string; session: string }[] = [];
      for (const [index, entry] of entries.entries()) {
        setProgress(`Analysing ${index + 1} of ${entries.length} (${entry.name})…`);
        setEntries((prev) => prev.map((x, j) => (j === index ? { ...x, status: "running" } : x)));
        const response = entry.sampleId
          ? await fetch("/api/analyze-sample", {
              method: "POST",
              headers: { "X-Aranya": "lab", "Content-Type": "application/json" },
              body: JSON.stringify({ sample_id: entry.sampleId }),
            })
          : await fetch(`/api/analyze?filename=${encodeURIComponent(entry.file!.name)}`, {
              method: "POST",
              headers: { "X-Aranya": "lab" },
              body: entry.file,
            });
        const body = await response.json();
        if (!response.ok) {
          setEntries((prev) => prev.map((x, j) => (j === index ? { ...x, status: "error" } : x)));
          throw new Error(`${entry.name}: ${body.error}`);
        }
        setEntries((prev) =>
          prev.map((x, j) => (j === index ? { ...x, status: "done", verdict: body.verdict } : x)),
        );
        items.push({ id: body.id, session: entry.session });
      }
      setProgress("Grouping unfamiliar observations (HDBSCAN + 25x resampling)…");
      const response = await fetch("/api/cluster", {
        method: "POST",
        headers: { "X-Aranya": "lab", "Content-Type": "application/json" },
        body: JSON.stringify({ items }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error);
      setReport(body);
      onDone();
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Batch failed.");
    } finally {
      setProgress("");
    }
  };

  const audioCount = entries.filter((e) => e.modality === "audio").length;
  const imageCount = entries.filter((e) => e.modality === "image").length;

  return (
    <section className="mt-6 border border-sage-border bg-white/50 p-5" aria-label="Batch pattern discovery">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="font-mono text-xs uppercase tracking-[0.12em] text-moss">
            Batch discovery · repeated unfamiliar audio or image patterns
          </h2>
          <p className="mt-2 max-w-3xl text-sm text-ink-muted">
            Technical minimum is <strong>4 unfamiliar items</strong> to run resampling stability. In real Western Ghats tests,{" "}
            <strong>4 + 4 formed 0 clusters</strong> while <strong>5 + 5 formed 2 clean clusters</strong> — so aim for{" "}
            <strong>5+ examples per distinct pattern (10+ total)</strong>. Audio and images are always grouped separately.
          </p>
        </div>
        {demoBatch.length >= 4 ? (
          <button
            type="button"
            disabled={disabled || !!progress}
            onClick={loadDemoBatch}
            className="rounded-full border border-moss/50 bg-white px-4 py-1.5 font-mono text-xs text-forest hover:bg-sage/60 disabled:opacity-40"
          >
            Load {demoBatch.length} held-out audio clips (5 + 5)
          </button>
        ) : null}
      </div>

      <p className="mt-2 text-xs text-ink-muted">
        Give each file a session label (place and date). Multiple files from the same session count as one observation. Thresholds are never relaxed to force clusters.
      </p>

      <div className="mt-3 flex flex-wrap items-center gap-3">
        <input
          aria-label="Choose batch files"
          type="file"
          multiple
          accept=".wav,.flac,.ogg,.mp3,.jpg,.jpeg,.png"
          className="text-sm"
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            setEntries(
              files.map((file, i) => ({
                key: `${file.name}-${i}`,
                name: file.name,
                modality: /\.(wav|flac|ogg|mp3)$/i.test(file.name) ? "audio" : "image",
                file,
                session: "",
              })),
            );
            setReport(null);
            setError("");
          }}
        />
        {entries.length ? (
          <span className="font-mono text-xs text-ink-muted">
            {audioCount} audio · {imageCount} image{audioCount && imageCount ? " (grouped separately)" : ""}
          </span>
        ) : null}
      </div>

      {entries.length ? (
        <ul className="mt-3 space-y-2">
          {entries.map((entry, i) => (
            <li key={entry.key} className="flex flex-wrap items-center gap-3 text-sm">
              <span className="rounded bg-sage/70 px-1.5 py-0.5 font-mono text-[10px] uppercase">{entry.modality}</span>
              <span className="min-w-0 flex-1 truncate">{entry.name}</span>
              {entry.verdict ? (
                <span className="rounded-full border border-sage-border bg-white px-2 py-0.5 font-mono text-[11px]">
                  {VERDICT_LABEL[entry.verdict] ?? entry.verdict}
                </span>
              ) : entry.status === "running" ? (
                <span className="font-mono text-[11px] text-amber">running…</span>
              ) : null}
              <input
                aria-label={`Session for ${entry.name}`}
                placeholder="session label"
                value={entry.session}
                className="border border-sage-border bg-white px-2 py-1 text-xs"
                onChange={(e) => setEntries(entries.map((x, j) => (j === i ? { ...x, session: e.target.value } : x)))}
              />
            </li>
          ))}
        </ul>
      ) : null}

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={run}
          disabled={disabled || entries.length < 4 || !!progress}
          className="rounded-full bg-forest px-6 py-2 text-sm font-semibold text-white disabled:opacity-40"
        >
          {progress || "Analyse and group"}
        </button>
        {entries.length > 0 && entries.length < 10 ? (
          <span className="text-xs text-ink-muted">
            Note: under 10 items may return 0 clusters with HDBSCAN (min_cluster_size=3, min_samples=2).
          </span>
        ) : null}
      </div>

      {error ? <p role="alert" className="mt-3 text-sm text-rust">{error}</p> : null}

      {report ? (
        <div className="mt-4 space-y-3" aria-live="polite">
          {report.diagnostics && Object.keys(report.diagnostics.by_modality).length ? (
            <div className="grid gap-3 md:grid-cols-2">
              {Object.entries(report.diagnostics.by_modality).map(([modality, d]) => (
                <div key={modality} className="border border-sage-border bg-white/70 p-3 text-xs">
                  <p className="font-mono uppercase tracking-[0.08em] text-moss">
                    {modality} similarity diagnostics · {d.eligible} eligible
                  </p>
                  <p className="mt-1 font-mono">
                    clusters: {d.n_clusters} · ungrouped: {d.n_noise} · pairs: {d.similarity.pairs}
                  </p>
                  {d.similarity.pairs > 0 ? (
                    <p className="mt-1 font-mono text-ink-muted">
                      cosine min {d.similarity.min} · median {d.similarity.median} · mean {d.similarity.mean} · max {d.similarity.max} · ≥0.65: {d.similarity.pairs_above_065} · ≥0.75: {d.similarity.pairs_above_075}
                    </p>
                  ) : null}
                  {d.why_no_clusters ? <p className="mt-2 text-ink">{d.why_no_clusters}</p> : null}
                </div>
              ))}
            </div>
          ) : null}

          {report.groups.map((g, i) => (
            <div
              key={i}
              className={`border p-4 ${g.verdict === "candidate_biological_pattern" ? "border-amber/50 bg-amber-soft" : "border-sage-border bg-white/70"}`}
            >
              <p className="font-serif text-xl">
                Group {i + 1} ({g.modality}): {g.verdict === "candidate_biological_pattern" ? "worth expert review" : "not enough evidence"}
              </p>
              <p className="mt-1 font-mono text-xs">
                {g.files.length} {g.modality} files · {g.sessions} declared sessions · {g.stable ? "stable" : "unstable"}
                {typeof g.persistence === "number" ? ` (Jaccard ${g.persistence.toFixed(2)})` : ""} · mean cosine {g.similarity}
              </p>
              <p className="mt-2 break-words text-sm">{g.files.join(", ")}</p>
              {g.against.map((a) => <p key={a} className="mt-1 text-sm text-rust">{a}</p>)}
              {g.verdict === "candidate_biological_pattern" ? (
                <p className="mt-2 text-xs">
                  Repeated similarity pattern awaiting expert review — <strong>not unfamiliar biology confirmed and not a species discovery</strong>. Similarity clustering cannot tell whether a group is an out-of-bank known species, a related species, or a repeated background sound: review every file and verify session independence.
                </p>
              ) : null}
            </div>
          ))}

          {report.excluded.map((x) => (
            <p key={x.filename + x.reason} className="text-xs text-ink-muted">
              Left out: {x.filename}: {x.reason}
            </p>
          ))}
          {report.notes.map((n) => (
            <p key={n} className="border-l-2 border-amber pl-3 text-xs">{n}</p>
          ))}
        </div>
      ) : null}
    </section>
  );
}
