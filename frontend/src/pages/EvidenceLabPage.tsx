import { ArrowRight } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { BatchPanel, type DemoBatchSample } from "../components/lab/BatchPanel";

type Check = { name: string; status: string; detail: string };
type Detection = {
  category?: string; label?: string; scientific?: string; confidence: number;
  start?: number; end?: number; box?: [number, number, number, number];
};
type RefMatch = {
  closest: string; score_name: string; score: number; threshold: number;
  margin_vs_threshold?: number; top1_proto_sim?: number; proto_margin?: number; nn_sim?: number;
  inside_bank: boolean; is_probability?: boolean; bank: string;
};
type Result = {
  id: string; filename: string; modality: "audio" | "image"; verdict: string; engine_verdict: string;
  explanation: string; possible_match: string; priority: string; next_action: string; elapsed_sec: number;
  duration_sec?: number; spectrogram_png?: string; spectrogram_max_hz?: number; preview_png?: string;
  detections: Detection[]; checks: Check[]; notes: string[];
  reference_match?: RefMatch;
};
type StatusItem = { model: string; ready: boolean; role?: string; note?: string; precision?: string };
type Status = Record<string, StatusItem>;
type Sample = DemoBatchSample & {
  description: string;
  expected_note: string;
  is_bank_or_val_overlap: boolean;
};
type Queued = { id: string; filename: string; verdict: string; priority: string; next_action: string };

const VERDICTS: Record<string, { label: string; tone: string }> = {
  known_species: { label: "Known species", tone: "border-moss/40 bg-moss/10 text-forest" },
  noise_or_artefact: { label: "Noise or false trigger", tone: "border-rust/40 bg-rust-soft text-rust" },
  candidate_biological_pattern: { label: "Worth expert review", tone: "border-amber/50 bg-amber-soft text-[#6D4C12]" },
  ambiguous_insufficient_evidence: { label: "Not enough evidence", tone: "border-sage-border bg-white/60 text-ink" },
};
const PRIORITY_ORDER = ["critical", "high", "medium", "low"];
const heading = "font-mono text-xs uppercase tracking-[0.12em] text-moss";
const panel = "border border-sage-border bg-white/50 p-5";

function ThresholdBar({ match }: { match: RefMatch }) {
  // Display score relative to threshold without framing it as a calibrated probability.
  const isMargin = match.score_name === "proto_margin";
  const lo = isMargin ? -0.05 : 0.7;
  const hi = isMargin ? 0.15 : 1.0;
  const pct = (v: number) => Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100));
  const margin = match.margin_vs_threshold ?? match.score - match.threshold;

  return (
    <div className="mt-4 border border-sage-border bg-white/75 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-mono uppercase tracking-[0.08em] text-moss">
          Reference-bank comparison ({match.score_name})
        </span>
        <span className="rounded bg-sage px-2 py-0.5 font-mono text-[10px] uppercase">
          Similarity score — NOT a probability
        </span>
      </div>
      <div className="relative mt-3 h-3 w-full rounded-full bg-sage">
        <div
          aria-hidden="true"
          className={`h-full rounded-full ${match.inside_bank ? "bg-moss" : "bg-amber"}`}
          style={{ width: `${pct(match.score)}%` }}
        />
        <span
          aria-hidden="true"
          title={`Threshold ${match.threshold.toFixed(3)}`}
          className="absolute -top-1 h-5 w-0.5 bg-forest-deep"
          style={{ left: `${pct(match.threshold)}%` }}
        />
      </div>
      <div className="mt-2 flex flex-wrap justify-between gap-2 font-mono text-[11px]">
        <span>Score: <strong>{match.score.toFixed(4)}</strong></span>
        <span>Threshold: <strong>{match.threshold.toFixed(4)}</strong></span>
        <span>Distance: <strong>{margin >= 0 ? "+" : ""}{margin.toFixed(4)}</strong></span>
      </div>
      {(typeof match.top1_proto_sim === "number" || typeof match.nn_sim === "number") ? (
        <p className="mt-2 font-mono text-[11px] text-ink-muted">
          {typeof match.top1_proto_sim === "number" ? `prototype sim ${match.top1_proto_sim.toFixed(3)}` : ""}
          {typeof match.proto_margin === "number" ? ` · margin ${match.proto_margin.toFixed(3)}` : ""}
          {typeof match.nn_sim === "number" ? ` · nearest-neighbour ${match.nn_sim.toFixed(3)}` : ""}
        </p>
      ) : null}
      <p className="mt-1.5 text-xs text-ink-muted">Closest in {match.bank}: <strong>{match.closest}</strong>.</p>
    </div>
  );
}

export function EvidenceLabPage() {
  const [status, setStatus] = useState<Status | null>(null);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [offline, setOffline] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [selectedSample, setSelectedSample] = useState<Sample | null>(null);
  const [url, setUrl] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [queue, setQueue] = useState<Queued[]>([]);
  const [busy, setBusy] = useState(false);
  const [busyLabel, setBusyLabel] = useState("");
  const [error, setError] = useState("");
  const [time, setTime] = useState(0);
  const audio = useRef<HTMLAudioElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [s, q, sm] = await Promise.all([fetch("/api/status"), fetch("/api/session"), fetch("/api/samples")]);
      if (!s.ok || !q.ok) throw new Error("offline");
      setStatus(await s.json());
      setQueue(await q.json());
      if (sm.ok) {
        const body = await sm.json();
        setSamples(Array.isArray(body.samples) ? body.samples : []);
      }
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);

  const chooseFile = (next: File | null) => {
    setFile(next); setSelectedSample(null); setResult(null); setError(""); setTime(0);
    setUrl(next ? URL.createObjectURL(next) : "");
  };

  const runSample = async (sample: Sample) => {
    setFile(null); setUrl(""); setSelectedSample(sample); setResult(null); setError(""); setTime(0);
    setBusy(true);
    setBusyLabel(`Running live inference on ${sample.display_name}…`);
    try {
      const response = await fetch("/api/analyze-sample", {
        method: "POST",
        headers: { "X-Aranya": "lab", "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: sample.id }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error ?? "Sample analysis failed.");
      setResult(body);
      await refresh();
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Sample analysis failed.");
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  };

  const analyse = async () => {
    if (!file) return;
    setBusy(true); setBusyLabel(`Running live models on ${file.name}…`); setError(""); setResult(null);
    try {
      const response = await fetch(`/api/analyze?filename=${encodeURIComponent(file.name)}`, { method: "POST", headers: { "X-Aranya": "lab" }, body: file });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error ?? "Analysis failed.");
      setResult(body);
      await refresh();
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Analysis failed.");
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  };

  const isAudio = file ? /\.(wav|flac|ogg|mp3)$/i.test(file.name) : false;
  const seek = (seconds: number) => { if (audio.current) { audio.current.currentTime = seconds; void audio.current.play(); } };
  const verdict = result ? VERDICTS[result.verdict] : null;
  const singleSamples = samples.filter((s) => !s.batch_group);
  const demoBatch = samples.filter((s) => s.batch_group === "heldout_pair_10");

  return (
    <div className="mx-auto max-w-7xl px-5 py-10 sm:px-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className={heading}>Mission 02 · Live AI inference (runs on this computer)</p>
        <span className="rounded-full border border-moss/40 bg-moss/10 px-3 py-1 font-mono text-[11px] text-forest">
          Live processing · not precomputed reporting
        </span>
      </div>
      <h1 className="mt-2 font-serif text-4xl text-ink">Evidence Lab</h1>
      <p className="mt-3 max-w-3xl text-sm leading-relaxed text-ink-muted">
        Select a labelled test sample or upload a field recording / camera-trap photo. The models execute live on this computer, run ARANYA's conservative checks, and explain every acceptance, rejection, or ambiguity.
      </p>

      {offline ? (
        <p role="alert" className="mt-6 border border-rust/40 bg-rust-soft p-4 text-sm text-rust">
          The analysis server isn't running. Close any old window and double-click <code>start_aranya.bat</code> (or run <code>.venv\Scripts\python.exe scripts\run_evidence_lab.py</code>).
        </p>
      ) : status ? (
        <div className="mt-5 grid gap-3 md:grid-cols-3">
          {Object.entries(status).map(([key, s]) => (
            <div key={key} className={`border p-3 text-xs ${s.ready ? "border-moss/40 bg-moss/5" : "border-amber/60 bg-amber-soft/60"}`}>
              <div className="flex items-center justify-between gap-2">
                <strong className="font-mono">{s.model}</strong>
                <span className={`rounded-full border px-2 py-0.5 font-mono text-[10px] uppercase ${s.ready ? "border-moss/40 text-forest" : "border-rust/40 text-rust"}`}>
                  {s.ready ? "ready" : "not running"}
                </span>
              </div>
              {s.role ? <p className="mt-1 text-ink">{s.role}</p> : null}
              {s.note ? <p className="mt-1 text-[11px] text-ink-muted">{s.note}</p> : null}
            </div>
          ))}
        </div>
      ) : null}

      {singleSamples.length ? (
        <section className={`mt-6 ${panel}`} aria-label="Curated test samples">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className={heading}>Quick demo · run live inference on real test samples</h2>
            <p className="text-xs text-ink-muted">Labels shown here are for jury transparency only — never passed to the models.</p>
          </div>
          <div className="mt-3 grid gap-3 md:grid-cols-2 lg:grid-cols-4">
            {singleSamples.map((s) => (
              <button
                key={s.id}
                type="button"
                disabled={busy || offline}
                onClick={() => void runSample(s)}
                className={`border p-3 text-left transition hover:bg-sage/50 disabled:opacity-40 ${
                  selectedSample?.id === s.id ? "border-forest bg-sage/60" : "border-sage-border bg-white/75"
                }`}
              >
                <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase text-moss">
                  <span>{s.modality}</span>
                  <span>{s.is_bank_or_val_overlap ? "bank/val sample" : "held-out / test"}</span>
                </div>
                <p className="mt-1 text-sm font-medium text-ink">{s.label}</p>
                <p className="mt-1 text-xs text-ink-muted">{s.description}</p>
                <p className="mt-2 font-mono text-[10px] text-forest">▶ Run live analysis</p>
              </button>
            ))}
          </div>
          <p className="mt-3 text-xs text-ink-muted">
            Dataset note: Western Ghats BirdCLEF 2024 recordings are independent from CCT20 camera-trap photos (California / US Southwest fauna). ARANYA never links them as co-occurring observations.
          </p>
        </section>
      ) : null}

      <section className={`mt-6 ${panel}`} aria-label="Submit evidence">
        <label className={heading} htmlFor="evidence-file">Or upload your own file (WAV, FLAC, OGG, MP3, JPG, PNG)</label>
        <div className="mt-3 flex flex-wrap items-center gap-4">
          <input id="evidence-file" type="file" accept=".wav,.flac,.ogg,.mp3,.jpg,.jpeg,.png" onChange={(e) => chooseFile(e.target.files?.[0] ?? null)} className="text-sm" />
          <button type="button" onClick={analyse} disabled={!file || busy || offline} className="rounded-full bg-forest px-6 py-2 text-sm font-semibold text-white disabled:opacity-40">
            {busy ? "Running models…" : "Analyse upload"}
          </button>
          {busyLabel ? <span className="font-mono text-xs text-amber" role="status">{busyLabel}</span> : null}
        </div>
        {url && isAudio ? <audio ref={audio} controls src={url} onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)} className="mt-4 w-full" /> : null}
        {url && !isAudio && !result ? <img src={url} alt="Selected evidence" className="mt-4 max-h-80" /> : null}
        {error ? <p role="alert" className="mt-4 text-sm text-rust">{error}</p> : null}
      </section>

      {result && verdict ? (
        <div className="mt-6 grid gap-6 lg:grid-cols-[1.6fr_1fr]" aria-live="polite">
          <div className="min-w-0 space-y-6">
            <section className={panel}>
              <h2 className={heading}>
                1 · What was detected ({result.modality === "audio" ? "BirdNET v2.4" : "MegaDetector V6 — detection only"})
              </h2>
              {result.spectrogram_png ? (
                <>
                  <div className="relative mt-3">
                    <img src={`data:image/png;base64,${result.spectrogram_png}`} alt="Spectrogram of the recording" className="h-44 w-full" />
                    <span aria-hidden="true" className="absolute top-0 h-full w-px bg-amber" style={{ left: `${Math.min(100, (100 * time) / (result.duration_sec || 1))}%` }} />
                  </div>
                  <p className="mt-1 flex justify-between font-mono text-xs text-ink-muted"><span>0 s</span><span>frequency 0–{Math.round((result.spectrogram_max_hz ?? 0) / 1000)} kHz</span><span>{result.duration_sec} s</span></p>
                </>
              ) : null}
              {result.preview_png ? (
                <div className="mt-3">
                  <div className="relative inline-block max-w-full">
                    <img src={`data:image/png;base64,${result.preview_png}`} alt="Submitted photo with detector boxes" className="max-w-full" />
                    {result.detections.map((d, i) => d.box ? (
                      <span key={i} className="absolute border-2 border-amber" style={{ left: `${d.box[0] * 100}%`, top: `${d.box[1] * 100}%`, width: `${d.box[2] * 100}%`, height: `${d.box[3] * 100}%` }}>
                        <span className="bg-amber px-1 font-mono text-xs text-white">{d.category} {d.confidence.toFixed(2)}</span>
                      </span>
                    ) : null)}
                  </div>
                  <p className="mt-2 border-l-2 border-amber pl-3 text-xs text-ink-muted">
                    MegaDetector locates <strong>animal / person / vehicle</strong> boxes only — never a species name. Image reference bank covers California / US Southwest (CCT20), not Western Ghats fauna.
                  </p>
                </div>
              ) : null}
              {result.modality === "audio" ? (
                result.detections.length ? (
                  <>
                    <p className="mt-3 text-xs text-ink-muted">
                      BirdNET model scores are uncalibrated detector activations (not probabilities of truth).
                    </p>
                    <table className="mt-2 w-full text-left text-sm">
                      <thead className="font-mono text-xs text-ink-muted"><tr><th className="py-1">Time</th><th>BirdNET label</th><th className="text-right">Model score</th></tr></thead>
                      <tbody>
                        {[...result.detections].sort((a, b) => b.confidence - a.confidence).slice(0, 12).map((d, i) => (
                          <tr key={i} className="border-t border-sage-border">
                            <td className="py-1.5">
                              {url ? (
                                <button type="button" onClick={() => seek(d.start ?? 0)} className="font-mono text-xs underline">▶ {(d.start ?? 0).toFixed(1)}–{(d.end ?? 0).toFixed(1)} s</button>
                              ) : (
                                <span className="font-mono text-xs">{(d.start ?? 0).toFixed(1)}–{(d.end ?? 0).toFixed(1)} s</span>
                              )}
                            </td>
                            <td>{d.label}{d.scientific !== d.label ? <em className="ml-1 text-ink-muted">{d.scientific}</em> : null}</td>
                            <td className="text-right font-mono">{d.confidence.toFixed(2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </>
                ) : <p className="mt-3 text-sm text-ink-muted">No classifier detections reached the 0.05 score floor.</p>
              ) : null}
            </section>

            <section className={panel}>
              <h2 className={heading}>2 · Trying to prove it wrong</h2>
              <ol className="mt-3 space-y-3">
                {result.checks.map((c) => (
                  <li key={c.name} className="border-b border-sage-border pb-2 text-sm">
                    <span className="text-ink">{c.name}</span>
                    <span className="ml-2 rounded-full bg-sage/70 px-2 py-0.5 font-mono text-xs">{c.status}</span>
                    <p className="mt-1 text-xs text-ink-muted">{c.detail.replace(/_/g, " ")}</p>
                  </li>
                ))}
              </ol>
            </section>
          </div>

          <div className="min-w-0 space-y-6">
            <section className={`border p-5 ${verdict.tone}`}>
              <h2 className="font-mono text-xs uppercase tracking-[0.12em]">3 · Verdict</h2>
              <p className="mt-2 font-serif text-3xl">{verdict.label}</p>
              <p className="mt-3 text-sm leading-relaxed">{result.explanation}</p>
              {result.possible_match ? <p className="mt-2 text-sm">Possible match (unconfirmed): <strong>{result.possible_match}</strong></p> : null}
              {result.reference_match ? <ThresholdBar match={result.reference_match} /> : null}
              <p className="mt-3 font-mono text-xs text-ink-muted">Computed live on this computer in {result.elapsed_sec} s · file: {result.filename}</p>
            </section>
            <section className={panel}>
              <h2 className={heading}>4 · What to do next</h2>
              <p className="mt-2 text-sm">Priority: <strong className="capitalize">{result.priority}</strong></p>
              <p className="mt-1 text-sm text-ink-muted">{result.next_action}</p>
              {result.notes.map((n) => <p key={n} className="mt-3 border-l-2 border-amber pl-3 text-xs">{n}</p>)}
            </section>
          </div>
        </div>
      ) : null}

      <BatchPanel onDone={refresh} demoBatch={demoBatch} disabled={busy || offline} />

      {queue.length ? (
        <section className={`mt-6 ${panel}`}>
          <h2 className={heading}>This session's live investigation queue</h2>
          <ul className="mt-3">
            {[...queue].sort((a, b) => PRIORITY_ORDER.indexOf(a.priority) - PRIORITY_ORDER.indexOf(b.priority)).map((q) => (
              <li key={q.id} className="flex flex-wrap justify-between gap-2 border-t border-sage-border py-2 text-sm">
                <span className="truncate">{q.filename}</span>
                <span className="text-ink-muted">{VERDICTS[q.verdict]?.label}</span>
                <span className="font-mono text-xs uppercase">{q.priority}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-xs text-ink-muted">Held in memory only. Live results never change the saved Mission 02 evidence.</p>
        </section>
      ) : null}

      <section className="mt-8 grid gap-4 border-t border-sage-border pt-6 md:grid-cols-2" aria-label="Continue the ARANYA journey">
        <Link to="/mission02/falsification" className="group border border-sage-border bg-white/50 p-4 hover:bg-sage/40">
          <p className={heading}>Precomputed Mission 02 archive</p>
          <p className="mt-1 flex items-center gap-2 font-serif text-xl text-ink">
            Falsification Engine ledger <ArrowRight className="h-4 w-4 text-moss" aria-hidden="true" />
          </p>
          <p className="mt-1 text-xs text-ink-muted">Inspect all 596 saved Phase 6 verdicts and downgrade reasons (read-only).</p>
        </Link>
        <Link to="/investigate" className="group border border-amber/50 bg-amber-soft/50 p-4 hover:bg-amber-soft">
          <p className="font-mono text-xs uppercase tracking-[0.12em] text-[#6D4C12]">Next · Mission 12 · Synthetic demonstration</p>
          <p className="mt-1 flex items-center gap-2 font-serif text-xl text-ink">
            Plan field verification <ArrowRight className="h-4 w-4 text-[#6D4C12]" aria-hidden="true" />
          </p>
          <p className="mt-1 text-xs text-ink-muted">See how ARANYA turns uncertain species detections into a 30-unit expedition plan (synthetic dataset, zero hidden BLIND labels).</p>
        </Link>
      </section>
    </div>
  );
}
