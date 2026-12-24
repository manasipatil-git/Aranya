import { AlertCircle, ArrowRight, AudioLines, CheckCircle2, Pause, Play, Sparkles, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { PlainResultView, type AnalysisResult } from "../components/analysis/PlainResultView";

interface SampleItem {
  id: string;
  label: string;
  display_name: string;
  modality: "audio" | "image";
  description: string;
  expected_note?: string;
  batch_group?: string | null;
}

interface StatusInfo {
  audio?: { model: string; ready: boolean; note?: string };
}

type RunState = "idle" | "ready" | "running" | "done" | "error";

const SAMPLE_BADGE: Record<string, { label: string; cls: string }> = {
  aud_known_ashpri1: { label: "Known species", cls: "bg-[#EEF4EB] text-forest border-moss/40" },
  aud_known_rejected_bkcbul1: { label: "Borderline evidence", cls: "bg-amber-soft text-[#6D4C12] border-amber/50" },
  aud_heldout_grejun2: { label: "Unfamiliar species", cls: "bg-forest text-ivory border-white/25" },
  aud_heldout_indpit1: { label: "Unfamiliar species", cls: "bg-forest text-ivory border-white/25" },
  aud_heldout_false_accept_rewbul: { label: "Known mistake example", cls: "bg-rust-soft text-rust border-rust/40" },
};

const FRIENDLY_SUBTITLE: Record<string, string> = {
  aud_known_ashpri1: "A clear recording of a bird already in ARANYA's known species database. Expected to be recognised reliably.",
  aud_known_rejected_bkcbul1: "A short, challenging recording of a known bird. Demonstrates why ARANYA stays cautious when evidence is borderline.",
  aud_heldout_grejun2: "A real bird call intentionally left out of the comparison database. Shows how ARANYA avoids forcing a wrong known match.",
  aud_heldout_indpit1: "A distinctive call outside the comparison database. Shows how unfamiliar sounds are flagged for human review.",
  aud_heldout_false_accept_rewbul: "A documented mistake where an unfamiliar close relative is mistakenly matched. Included for scientific honesty.",
};

const ACCEPTED_AUDIO = /\.(wav|flac|ogg|mp3)$/i;

function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function BirdAudioPage() {
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [ready, setReady] = useState<boolean | null>(null);
  const [offline, setOffline] = useState(false);

  const [playingId, setPlayingId] = useState<string | null>(null);
  const [playErr, setPlayErr] = useState<Record<string, string>>({});
  const [playPos, setPlayPos] = useState<number>(0);
  const [playDur, setPlayDur] = useState<number>(0);
  const [activeAudioUrl, setActiveAudioUrl] = useState<string>("");

  const [busyId, setBusyId] = useState<string | null>(null);
  const [runState, setRunState] = useState<RunState>("idle");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadUrl, setUploadUrl] = useState<string>("");
  const [savedDemos, setSavedDemos] = useState<Array<{ id: string; verdict: string; possible_match: string; quality_tier: string; source: string }>>([]);

  const loadSavedDemos = async () => {
    try {
      const r = await fetch("/api/demo-results?modality=audio");
      if (!r.ok) return;
      const body = (await r.json()) as { records: typeof savedDemos };
      setSavedDemos(body.records);
    } catch {}
  };

  const playerRef = useRef<HTMLAudioElement>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  const loadMeta = useCallback(async () => {
    try {
      const [sRes, dRes] = await Promise.all([fetch("/api/status"), fetch("/api/samples")]);
      if (!sRes.ok || !dRes.ok) throw new Error("offline");
      const status = (await sRes.json()) as StatusInfo;
      const sampleBody = (await dRes.json()) as { samples: SampleItem[] };
      setReady(Boolean(status.audio?.ready));
      setSamples(sampleBody.samples.filter((s) => s.modality === "audio" && !s.batch_group));
      setOffline(false);
    } catch {
      setOffline(true);
      setReady(false);
    }
  }, []);

  useEffect(() => {
    void loadMeta();
  }, [loadMeta]);

  useEffect(() => {
    return () => {
      if (uploadUrl) URL.revokeObjectURL(uploadUrl);
    };
  }, [uploadUrl]);

  const togglePlay = async (sampleId: string) => {
    const src = `/api/sample-media?id=${encodeURIComponent(sampleId)}`;
    const el = playerRef.current;
    if (!el) return;
    setPlayErr((prev) => {
      const next = { ...prev };
      delete next[sampleId];
      return next;
    });
    if (playingId === sampleId && !el.paused) {
      el.pause();
      setPlayingId(null);
      return;
    }
    const targetHref = new URL(src, window.location.href).href;
    if (el.src !== targetHref) {
      el.src = src;
      el.load();
      setPlayPos(0);
      setPlayDur(0);
    }
    setActiveAudioUrl(src);
    setPlayingId(sampleId);
    try {
      await el.play();
    } catch (err) {
      setPlayingId(null);
      setPlayErr((prev) => ({
        ...prev,
        [sampleId]:
          err instanceof Error && err.message
            ? `Could not play recording: ${err.message}`
            : "Could not play recording. Ensure ARANYA is running via start_aranya.bat.",
      }));
    }
  };

  const analyseSample = async (sample: SampleItem) => {
    setBusyId(sample.id);
    setRunState("running");
    setError("");
    setResult(null);
    const mediaUrl = `/api/sample-media?id=${encodeURIComponent(sample.id)}`;
    setActiveAudioUrl(mediaUrl);
    try {
      const res = await fetch("/api/analyze-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Aranya": "lab" },
        body: JSON.stringify({ sample_id: sample.id }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ?? "Could not analyse this recording right now.");
      setResult(body as AnalysisResult);
      setRunState("done");
      setTimeout(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
    } catch (err) {
      setRunState("error");
      setError(
        err instanceof Error
          ? err.message
          : "ARANYA could not run the recording analysis. Make sure ARANYA was launched with start_aranya.bat.",
      );
    } finally {
      setBusyId(null);
    }
  };

  const handleChooseFile = (next: File | null) => {
    setError("");
    setResult(null);
    if (uploadUrl) {
      URL.revokeObjectURL(uploadUrl);
      setUploadUrl("");
    }
    if (!next) {
      setUploadFile(null);
      setRunState("idle");
      return;
    }
    if (!ACCEPTED_AUDIO.test(next.name)) {
      setUploadFile(null);
      setRunState("error");
      setError("Unsupported file type. Please choose a WAV, FLAC, OGG, or MP3 bird recording.");
      return;
    }
    if (next.size === 0) {
      setUploadFile(null);
      setRunState("error");
      setError("That file appears to be empty. Please choose a valid recording.");
      return;
    }
    if (next.size > 60 * 1024 * 1024) {
      setUploadFile(null);
      setRunState("error");
      setError("This recording is larger than 60 MB. Please trim it or choose a smaller file.");
      return;
    }
    const objUrl = URL.createObjectURL(next);
    setUploadFile(next);
    setUploadUrl(objUrl);
    setActiveAudioUrl(objUrl);
    setRunState("ready");
  };

  const analyseUpload = async () => {
    if (!uploadFile) return;
    setBusyId("upload");
    setRunState("running");
    setError("");
    setResult(null);
    try {
      const res = await fetch(`/api/analyze?filename=${encodeURIComponent(uploadFile.name)}`, {
        method: "POST",
        headers: { "X-Aranya": "lab" },
        body: uploadFile,
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ?? "Could not analyse this recording.");
      setResult(body as AnalysisResult);
      setRunState("done");
      setTimeout(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
    } catch (err) {
      setRunState("error");
      setError(
        err instanceof Error
          ? err.message
          : "ARANYA could not run the recording analysis. Make sure ARANYA was launched with start_aranya.bat.",
      );
    } finally {
      setBusyId(null);
    }
  };

  const seekAudio = (sec: number) => {
    const el = playerRef.current;
    if (!el || !activeAudioUrl) return;
    const targetHref = new URL(activeAudioUrl, window.location.href).href;
    if (el.src !== targetHref) {
      el.src = activeAudioUrl;
    }
    el.currentTime = sec;
    void el.play().catch(() => {});
  };

  const uploadDisabledReason = offline
    ? "Local analysis server is offline — launch ARANYA with start_aranya.bat."
    : ready === false
      ? "BirdNET audio model is unavailable — launch ARANYA with start_aranya.bat."
      : !uploadFile
        ? "Select a WAV, FLAC, OGG, or MP3 file first."
        : busyId !== null
          ? "Another analysis is currently running."
          : "";
  const canAnalyseUpload = !uploadDisabledReason;

  return (
    <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 sm:py-14 lg:px-8">
      {/* Shared audio player with real duration/position tracking */}
      <audio
        ref={playerRef}
        preload="metadata"
        onTimeUpdate={(e) => setPlayPos(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setPlayDur(e.currentTarget.duration)}
        onDurationChange={(e) => setPlayDur(e.currentTarget.duration)}
        onEnded={() => setPlayingId(null)}
        onError={() => {
          if (playingId) {
            setPlayErr((prev) => ({
              ...prev,
              [playingId]: "Audio stream failed to load from the local server.",
            }));
          }
          setPlayingId(null);
        }}
        className="hidden"
      />

      {/* HERO HEADER */}
      <section className="overflow-hidden rounded-3xl border border-forest/15 bg-forest text-ivory shadow-card">
        <div className="grid items-center gap-8 lg:grid-cols-12">
          <div className="p-7 sm:p-10 lg:col-span-7">
            <span className="inline-flex items-center gap-2 rounded-full border border-amber/50 bg-amber/15 px-3.5 py-1 text-xs font-semibold text-[#F5DBAA]">
              <AudioLines className="h-3.5 w-3.5" aria-hidden="true" />
              Bird Recording Investigation
            </span>
            <h1 className="mt-5 font-serif text-4xl font-semibold leading-tight text-white sm:text-5xl">
              Discover which birds may be calling in a recording.
            </h1>
            <p className="mt-4 max-w-2xl text-base leading-relaxed text-sage/90 sm:text-lg">
              Listen to a ready-made sample below or upload your own field recording. ARANYA runs
              BirdNET live on this computer, checks whether the sound matches known species, and
              explains its reasoning in plain English.
            </p>
            <div className="mt-6 flex flex-wrap items-center gap-3 text-xs">
              {offline ? (
                <span className="rounded-full border border-rust/50 bg-rust-soft px-3.5 py-1.5 font-semibold text-rust">
                  Local analysis server is offline — launch with start_aranya.bat
                </span>
              ) : ready ? (
                <span className="rounded-full border border-moss/60 bg-moss/30 px-3.5 py-1.5 font-semibold text-white">
                  ● Live BirdNET audio analysis is ready
                </span>
              ) : ready === false ? (
                <span className="rounded-full border border-amber/60 bg-amber/20 px-3.5 py-1.5 font-semibold text-[#F5DBAA]">
                  Audio model unavailable — launch with start_aranya.bat
                </span>
              ) : null}
            </div>
          </div>
          <div className="hidden h-full lg:col-span-5 lg:block">
            <img
              src="/art/card_audio.jpg"
              alt="Songbird perched on a mossy branch in misty morning light"
              className="h-full min-h-[300px] w-full object-cover"
            />
          </div>
        </div>
      </section>

      {/* TRY A SAMPLE */}
      <section className="mt-14">
        <p className="text-xs font-bold uppercase tracking-[0.16em] text-moss">
          Step 1 · No file needed
        </p>
        <h2 className="mt-1 font-serif text-3xl font-semibold text-forest">
          Try a verified sample recording
        </h2>
        <p className="mt-2 max-w-2xl text-sm text-ink-muted">
          Click <strong>Play sample</strong> to listen (duration and playback position appear on the
          card), then <strong>Analyse sample</strong> to run live BirdNET recognition.
        </p>

        {!offline && samples.length === 0 ? (
          <div className="mt-6 rounded-2xl border border-amber/50 bg-amber-soft px-5 py-4 text-sm text-[#5B4112]">
            <p>
              Curated sample recordings are not installed in <code>data/v2/audio_files/</code> on this
              computer (excluded from Git under BirdCLEF 2024 rules). You can still upload your own{" "}
              <strong>WAV, FLAC, OGG, or MP3</strong> recording below, or inspect genuine saved Phase 6 results.
            </p>
            <button
              type="button"
              onClick={() => void loadSavedDemos()}
              className="mt-3 rounded-full border border-forest/30 bg-white px-4 py-1.5 text-xs font-semibold text-forest hover:bg-sage"
            >
              View saved Phase 6 results (not live AI)
            </button>
          </div>
        ) : null}

        {savedDemos.length > 0 ? (
          <div className="mt-6 rounded-2xl border border-amber/50 bg-white p-5 shadow-card">
            <p className="text-xs font-bold uppercase tracking-[0.14em] text-[#6D4C12]">
              Saved Phase 6 audio results — NOT live AI inference
            </p>
            <ul className="mt-3 divide-y divide-sage-border text-sm">
              {savedDemos.map((d) => (
                <li key={d.id} className="flex flex-wrap items-center justify-between gap-2 py-2">
                  <span className="font-mono text-xs text-forest">{d.id}</span>
                  <span className="rounded-full bg-sage px-2.5 py-0.5 text-xs font-semibold text-forest">{d.verdict}</span>
                  <span className="text-xs text-ink-muted">quality: {d.quality_tier}</span>
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        <div className="mt-8 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {samples.map((s) => {
            const badge = SAMPLE_BADGE[s.id] ?? { label: "Sample", cls: "bg-sage text-forest border-sage-border" };
            const isPlaying = playingId === s.id;
            const isBusy = busyId === s.id;
            const pct = isPlaying && playDur > 0 && Number.isFinite(playDur) ? Math.min(100, (playPos / playDur) * 100) : 0;
            const errMsg = playErr[s.id];

            return (
              <article
                key={s.id}
                className="flex flex-col justify-between overflow-hidden rounded-2xl border border-sage-border bg-white shadow-card transition hover:border-moss/50"
              >
                <div>
                  <div className="relative flex h-28 flex-col justify-between overflow-hidden bg-gradient-to-br from-forest-deep via-forest to-[#2F4635] px-4 py-3">
                    {/* Neutral acoustic waveform graphic — never displays one species photo as another */}
                    <svg
                      aria-hidden="true"
                      viewBox="0 0 320 64"
                      preserveAspectRatio="none"
                      className="pointer-events-none absolute inset-x-0 bottom-0 h-16 w-full opacity-35"
                    >
                      <path
                        d="M0 32 Q12 18 24 32 T48 32 T72 18 T96 46 T120 12 T144 50 T168 20 T192 42 T216 26 T240 38 T264 22 T288 40 T320 32"
                        fill="none"
                        stroke="#D3D2C7"
                        strokeWidth="2"
                      />
                      <path
                        d="M0 32 Q16 24 32 32 T64 32 T96 22 T128 44 T160 16 T192 46 T224 24 T256 36 T288 28 T320 32"
                        fill="none"
                        stroke="#B98A42"
                        strokeWidth="1.5"
                      />
                    </svg>
                    <span className={`relative z-10 w-fit rounded-full border px-2.5 py-0.5 text-[11px] font-semibold shadow-sm ${badge.cls}`}>
                      {badge.label}
                    </span>
                    <span className="relative z-10 font-mono text-[10px] uppercase tracking-[0.1em] text-sage/85">
                      Audio recording · no species photo
                    </span>
                  </div>
                  <div className="p-5">
                    <h3 className="font-serif text-xl font-semibold text-forest">
                      {s.label.replace(/^[^·]+·\s*/, "")}
                    </h3>
                    <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                      {FRIENDLY_SUBTITLE[s.id] ?? s.description}
                    </p>
                    {isPlaying ? (
                      <div className="mt-3 rounded-xl bg-ivory px-3 py-2">
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-sage-border">
                          <div className="h-full bg-moss transition-all" style={{ width: `${pct}%` }} />
                        </div>
                        <div className="mt-1 flex justify-between font-mono text-[11px] text-ink-muted">
                          <span>{fmtTime(playPos)}</span>
                          <span>{fmtTime(playDur)}</span>
                        </div>
                      </div>
                    ) : null}
                    {errMsg ? (
                      <p role="alert" className="mt-2 text-xs text-rust">{errMsg}</p>
                    ) : null}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2 border-t border-sage-border bg-ivory/60 px-5 py-3.5">
                  <button
                    type="button"
                    disabled={offline}
                    onClick={() => void togglePlay(s.id)}
                    className="inline-flex items-center gap-1.5 rounded-full border border-forest/25 bg-white px-3.5 py-1.5 text-xs font-semibold text-forest hover:bg-sage disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {isPlaying ? <Pause className="h-3.5 w-3.5" aria-hidden="true" /> : <Play className="h-3.5 w-3.5" aria-hidden="true" />}
                    {isPlaying ? "Pause" : "Play sample"}
                  </button>
                  <button
                    type="button"
                    disabled={offline || !ready || busyId !== null}
                    onClick={() => void analyseSample(s)}
                    className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-full bg-forest px-4 py-1.5 text-xs font-semibold text-white hover:bg-moss disabled:cursor-not-allowed disabled:bg-sage-border disabled:text-ink-muted"
                  >
                    <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                    {isBusy ? "Analysing…" : "Analyse sample"}
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {/* UPLOAD YOUR OWN */}
      <section className="mt-14 rounded-3xl border border-sage-border bg-white p-6 shadow-card sm:p-8">
        <div className="grid gap-8 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <p className="text-xs font-bold uppercase tracking-[0.16em] text-moss">
              Or use your own audio
            </p>
            <h2 className="mt-1 font-serif text-3xl font-semibold text-forest">
              Upload your own bird recording
            </h2>
            <p className="mt-2 text-sm text-ink-muted">
              Supported formats: <strong>WAV, FLAC, OGG, MP3</strong> (up to 60 MB). Your recording
              stays strictly on this computer and is never uploaded to the internet.
            </p>

            <label
              htmlFor="bird-upload"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleChooseFile(e.dataTransfer.files?.[0] ?? null);
              }}
              className="mt-6 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-sage-border bg-ivory/60 px-6 py-10 text-center transition hover:border-moss hover:bg-sage/40"
            >
              <Upload className="h-8 w-8 text-moss" aria-hidden="true" />
              <span className="mt-3 text-sm font-semibold text-forest">
                {uploadFile ? uploadFile.name : "Click or drag a bird recording here"}
              </span>
              <span className="mt-1 text-xs text-ink-muted">
                {uploadFile
                  ? `${(uploadFile.size / 1024).toFixed(0)} KB · selected`
                  : "Best results come from clear 5–60 second outdoor recordings"}
              </span>
              <input
                id="bird-upload"
                type="file"
                accept=".wav,.flac,.ogg,.mp3"
                className="sr-only"
                onChange={(e) => {
                  handleChooseFile(e.target.files?.[0] ?? null);
                  e.currentTarget.value = "";
                }}
              />
            </label>

            {uploadUrl ? (
              <audio controls src={uploadUrl} className="mt-4 w-full" />
            ) : null}

            <div className="mt-5 flex flex-wrap items-center gap-4">
              <button
                type="button"
                disabled={!canAnalyseUpload}
                onClick={() => void analyseUpload()}
                className={`inline-flex items-center gap-2 rounded-full px-6 py-2.5 text-sm font-semibold transition ${
                  canAnalyseUpload
                    ? "bg-forest text-white shadow-sm hover:bg-moss"
                    : "cursor-not-allowed bg-sage text-ink-muted border border-sage-border"
                }`}
              >
                <Sparkles className="h-4 w-4" aria-hidden="true" />
                {busyId === "upload" ? "Analysing…" : "Analyse my recording"}
              </button>

              {busyId === "upload" ? (
                <span className="text-xs font-semibold text-moss" role="status">
                  Analysing with BirdNET on this computer…
                </span>
              ) : runState === "done" && uploadFile ? (
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-forest">
                  <CheckCircle2 className="h-4 w-4 text-moss" aria-hidden="true" />
                  Analysis completed
                </span>
              ) : canAnalyseUpload ? (
                <span className="text-xs font-semibold text-forest">● Ready to analyse</span>
              ) : uploadDisabledReason ? (
                <span className="inline-flex items-center gap-1.5 text-xs text-ink-muted">
                  <AlertCircle className="h-3.5 w-3.5 shrink-0 text-amber" aria-hidden="true" />
                  {uploadDisabledReason}
                </span>
              ) : null}
            </div>
          </div>

          <div className="rounded-2xl border border-sage-border bg-ivory/70 p-6 lg:col-span-5">
            <h3 className="font-serif text-xl font-semibold text-forest">
              What happens after you upload?
            </h3>
            <ol className="mt-4 space-y-3 text-sm text-ink-muted">
              <li><strong className="text-forest">1. Quality check:</strong> ARANYA checks recording clarity, silence, and background distortion.</li>
              <li><strong className="text-forest">2. Live listening:</strong> BirdNET scans your recording on this computer and generates a sound picture.</li>
              <li><strong className="text-forest">3. Careful comparison:</strong> Sounds are compared against ARANYA's known species database — never guessing when uncertain.</li>
              <li><strong className="text-forest">4. Plain-English answer:</strong> You get what was found, what supports it, what remains unknown, and what to check next.</li>
            </ol>
          </div>
        </div>

        {error ? (
          <p role="alert" className="mt-6 rounded-2xl border border-rust/40 bg-rust-soft px-5 py-4 text-sm text-rust">
            {error}
          </p>
        ) : null}
      </section>

      {/* ANALYSIS RESULT */}
      <div ref={resultRef} className="mt-12">
        {result ? (
          <PlainResultView result={result} onSeekAudio={seekAudio} audioUrl={activeAudioUrl} />
        ) : null}
      </div>

      {/* NEXT STEP */}
      <div className="mt-12 flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-sage-border bg-sage/50 px-6 py-5">
        <p className="text-sm text-forest">
          Want to inspect a camera-trap photograph or compare multiple recordings at once?
        </p>
        <div className="flex flex-wrap gap-3">
          <Link to="/photo" className="inline-flex items-center gap-1.5 rounded-full border border-sage-border bg-white px-4 py-2 text-xs font-semibold text-forest hover:bg-sage">
            Analyse a photo <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
          <Link to="/lab" className="inline-flex items-center gap-1.5 rounded-full bg-forest px-4 py-2 text-xs font-semibold text-white hover:bg-moss">
            Open full Evidence Lab <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>
      </div>
    </div>
  );
}
