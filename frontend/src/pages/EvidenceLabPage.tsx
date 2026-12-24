import { useCallback, useEffect, useRef, useState } from "react";
import { BatchPanel } from "../components/lab/BatchPanel";

type Check = { name: string; status: string; detail: string };
type Detection = { category?: string; label?: string; scientific?: string; confidence: number; start?: number; end?: number; box?: [number, number, number, number] };
type Result = {
  id: string; filename: string; modality: "audio" | "image"; verdict: string; engine_verdict: string;
  explanation: string; possible_match: string; priority: string; next_action: string; elapsed_sec: number;
  duration_sec?: number; spectrogram_png?: string; spectrogram_max_hz?: number; preview_png?: string;
  detections: Detection[]; checks: Check[]; notes: string[];
  reference_match?: { closest: string; score_name: string; score: number; threshold: number; inside_bank: boolean; bank: string };
};
type Status = Record<string, { model: string; ready: boolean }>;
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

export function EvidenceLabPage() {
  const [status, setStatus] = useState<Status | null>(null);
  const [offline, setOffline] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [queue, setQueue] = useState<Queued[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [time, setTime] = useState(0);
  const audio = useRef<HTMLAudioElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [s, q] = await Promise.all([fetch("/api/status"), fetch("/api/session")]);
      if (!s.ok || !q.ok) throw new Error("offline");
      setStatus(await s.json());
      setQueue(await q.json());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);

  const choose = (next: File | null) => {
    setFile(next); setResult(null); setError(""); setTime(0);
    setUrl(next ? URL.createObjectURL(next) : "");
  };

  const analyse = async () => {
    if (!file) return;
    setBusy(true); setError(""); setResult(null);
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
    }
  };

  const isAudio = file ? /\.(wav|flac|ogg|mp3)$/i.test(file.name) : false;
  const seek = (seconds: number) => { if (audio.current) { audio.current.currentTime = seconds; void audio.current.play(); } };
  const verdict = result ? VERDICTS[result.verdict] : null;

  return (
    <div className="mx-auto max-w-7xl px-5 py-10 sm:px-8">
      <p className={heading}>Mission 02 · Live analysis</p>
      <h1 className="mt-2 font-serif text-4xl text-ink">Evidence Lab</h1>
      <p className="mt-3 max-w-2xl text-sm leading-relaxed text-ink-muted">
        Submit one field recording or camera-trap photo. The models run on this computer. ARANYA shows what they found, what argues against it, and what to check next.
      </p>

      {offline ? (
        <p role="alert" className="mt-6 border border-rust/40 bg-rust-soft p-4 text-sm text-rust">
          The analysis server isn't running. Start it with <code>python scripts/run_evidence_lab.py</code> and open the address it prints.
        </p>
      ) : status ? (
        <ul className="mt-5 flex flex-wrap gap-2 font-mono text-xs">
          {Object.values(status).map((s) => (
            <li key={s.model} className={`rounded-full border px-3 py-1 ${s.ready ? "border-moss/40 text-forest" : "border-rust/40 text-rust"}`}>
              {s.model}: {s.ready ? "installed" : "not installed"}
            </li>
          ))}
        </ul>
      ) : null}

      <section className={`mt-6 ${panel}`} aria-label="Submit evidence">
        <label className={heading} htmlFor="evidence-file">1 · Choose evidence (WAV, FLAC, OGG, MP3, JPG, PNG)</label>
        <div className="mt-3 flex flex-wrap items-center gap-4">
          <input id="evidence-file" type="file" accept=".wav,.flac,.ogg,.mp3,.jpg,.jpeg,.png" onChange={(e) => choose(e.target.files?.[0] ?? null)} className="text-sm" />
          <button type="button" onClick={analyse} disabled={!file || busy || offline} className="rounded-full bg-forest px-6 py-2 text-sm font-semibold text-white disabled:opacity-40">
            {busy ? "Running models…" : "Analyse"}
          </button>
        </div>
        {url && isAudio ? <audio ref={audio} controls src={url} onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)} className="mt-4 w-full" /> : null}
        {url && !isAudio && !result ? <img src={url} alt="Selected evidence" className="mt-4 max-h-80" /> : null}
        {error ? <p role="alert" className="mt-4 text-sm text-rust">{error}</p> : null}
      </section>

      {result && verdict ? (
        <div className="mt-6 grid gap-6 lg:grid-cols-[1.6fr_1fr]" aria-live="polite">
          <div className="min-w-0 space-y-6">
            <section className={panel}>
              <h2 className={heading}>2 · What was detected</h2>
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
                <div className="relative mt-3 inline-block max-w-full">
                  <img src={`data:image/png;base64,${result.preview_png}`} alt="Submitted photo with detector boxes" className="max-w-full" />
                  {result.detections.map((d, i) => d.box ? (
                    <span key={i} className="absolute border-2 border-amber" style={{ left: `${d.box[0] * 100}%`, top: `${d.box[1] * 100}%`, width: `${d.box[2] * 100}%`, height: `${d.box[3] * 100}%` }}>
                      <span className="bg-amber px-1 font-mono text-xs text-white">{d.category} {d.confidence.toFixed(2)}</span>
                    </span>
                  ) : null)}
                </div>
              ) : null}
              {result.modality === "audio" ? (
                result.detections.length ? (
                  <table className="mt-4 w-full text-left text-sm">
                    <thead className="font-mono text-xs text-ink-muted"><tr><th className="py-1">Time</th><th>BirdNET label</th><th className="text-right">Model score</th></tr></thead>
                    <tbody>
                      {[...result.detections].sort((a, b) => b.confidence - a.confidence).slice(0, 12).map((d, i) => (
                        <tr key={i} className="border-t border-sage-border">
                          <td className="py-1.5"><button type="button" onClick={() => seek(d.start ?? 0)} className="font-mono text-xs underline">▶ {d.start}–{d.end} s</button></td>
                          <td>{d.label}{d.scientific !== d.label ? <em className="ml-1 text-ink-muted">{d.scientific}</em> : null}</td>
                          <td className="text-right font-mono">{d.confidence.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : <p className="mt-3 text-sm text-ink-muted">No classifier detections.</p>
              ) : null}
            </section>

            <section className={panel}>
              <h2 className={heading}>3 · Trying to prove it wrong</h2>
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
              <h2 className="font-mono text-xs uppercase tracking-[0.12em]">4 · Verdict</h2>
              <p className="mt-2 font-serif text-3xl">{verdict.label}</p>
              <p className="mt-3 text-sm leading-relaxed">{result.explanation}</p>
              {result.possible_match ? <p className="mt-2 text-sm">Possible match (unconfirmed): <strong>{result.possible_match}</strong></p> : null}
              {result.reference_match ? (
                <p className="mt-3 font-mono text-xs">
                  Closest in our bank: {result.reference_match.closest} · {result.reference_match.score.toFixed(3)} vs threshold {result.reference_match.threshold.toFixed(3)} · {result.reference_match.bank}. This is a similarity score, not a probability.
                </p>
              ) : null}
              <p className="mt-3 font-mono text-xs text-ink-muted">Computed just now in {result.elapsed_sec} s</p>
            </section>
            <section className={panel}>
              <h2 className={heading}>5 · What to do next</h2>
              <p className="mt-2 text-sm">Priority: <strong className="capitalize">{result.priority}</strong></p>
              <p className="mt-1 text-sm text-ink-muted">{result.next_action}</p>
              {result.notes.map((n) => <p key={n} className="mt-3 border-l-2 border-amber pl-3 text-xs">{n}</p>)}
            </section>
          </div>
        </div>
      ) : null}

      <BatchPanel onDone={refresh} />

      {queue.length ? (
        <section className={`mt-6 ${panel}`}>
          <h2 className={heading}>This session's investigation queue</h2>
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
    </div>
  );
}
