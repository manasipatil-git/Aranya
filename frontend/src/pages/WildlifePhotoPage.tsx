import { AlertCircle, ArrowRight, Camera, CheckCircle2, Info, Sparkles, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { PlainResultView, type AnalysisResult } from "../components/analysis/PlainResultView";

interface SampleItem {
  id: string;
  label: string;
  display_name: string;
  modality: "audio" | "image";
  description: string;
}

interface StatusInfo {
  detector?: { model: string; ready: boolean };
  encoder?: { model: string; ready: boolean; note?: string };
}

type RunState = "idle" | "ready" | "running" | "done" | "error";

const PHOTO_META: Record<string, { title: string; badge: string; badgeCls: string; explains: string }> = {
  img_animal_cct20: {
    title: "Animal detection example",
    badge: "Wildlife box",
    badgeCls: "bg-[#EEF4EB] text-forest border-moss/40",
    explains: "A real camera-trap frame containing wildlife. Demonstrates how MegaDetector draws a box around the animal without claiming to know its exact species.",
  },
  img_vehicle_cct20: {
    title: "Vehicle detection example",
    badge: "Non-wildlife trigger",
    badgeCls: "bg-rust-soft text-rust border-rust/40",
    explains: "A moving vehicle that triggered the trail camera. Demonstrates how ARANYA filters out human activity instead of counting it as wildlife.",
  },
  img_empty_cct20: {
    title: "Empty camera-trap frame",
    badge: "No detection",
    badgeCls: "bg-sage text-forest border-sage-border",
    explains: "A frame where no animal is detected. Demonstrates why ARANYA treats a blank result as unconfirmed — never proof that wildlife is absent.",
  },
};

const ACCEPTED_IMAGE = /\.(jpe?g|png)$/i;

export function WildlifePhotoPage() {
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [detectorReady, setDetectorReady] = useState<boolean | null>(null);
  const [speciesReady, setSpeciesReady] = useState<boolean>(false);
  const [offline, setOffline] = useState(false);
  const [imgErrors, setImgErrors] = useState<Record<string, boolean>>({});

  const [busyId, setBusyId] = useState<string | null>(null);
  const [runState, setRunState] = useState<RunState>("idle");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [savedDemos, setSavedDemos] = useState<Array<{ id: string; verdict: string; possible_match: string; quality_tier: string; source: string }>>([]);

  const loadSavedDemos = async () => {
    try {
      const r = await fetch("/api/demo-results?modality=image");
      if (!r.ok) return;
      const body = (await r.json()) as { records: typeof savedDemos };
      setSavedDemos(body.records);
    } catch {}
  };

  const resultRef = useRef<HTMLDivElement>(null);

  const loadMeta = useCallback(async () => {
    try {
      const [sRes, dRes] = await Promise.all([fetch("/api/status"), fetch("/api/samples")]);
      if (!sRes.ok || !dRes.ok) throw new Error("offline");
      const status = (await sRes.json()) as StatusInfo;
      const sampleBody = (await dRes.json()) as { samples: SampleItem[] };
      setDetectorReady(Boolean(status.detector?.ready));
      setSpeciesReady(Boolean(status.encoder?.ready));
      setSamples(sampleBody.samples.filter((s) => s.modality === "image"));
      setOffline(false);
    } catch {
      setOffline(true);
      setDetectorReady(false);
    }
  }, []);

  useEffect(() => {
    void loadMeta();
  }, [loadMeta]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const analyseSample = async (sample: SampleItem) => {
    setBusyId(sample.id);
    setRunState("running");
    setError("");
    setResult(null);
    try {
      const res = await fetch("/api/analyze-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Aranya": "lab" },
        body: JSON.stringify({ sample_id: sample.id }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ?? "Could not analyse this photograph.");
      setResult(body as AnalysisResult);
      setRunState("done");
      setTimeout(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
    } catch (err) {
      setRunState("error");
      setError(
        err instanceof Error
          ? err.message
          : "ARANYA could not analyse this photograph. Make sure ARANYA was launched with start_aranya.bat.",
      );
    } finally {
      setBusyId(null);
    }
  };

  const handleChooseFile = (next: File | null) => {
    setError("");
    setResult(null);
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      setPreviewUrl("");
    }
    if (!next) {
      setUploadFile(null);
      setRunState("idle");
      return;
    }
    if (!ACCEPTED_IMAGE.test(next.name)) {
      setUploadFile(null);
      setRunState("error");
      setError("Unsupported file type. Please choose a JPG or PNG camera-trap photograph.");
      return;
    }
    if (next.size === 0) {
      setUploadFile(null);
      setRunState("error");
      setError("That file appears to be empty. Please choose a valid photograph.");
      return;
    }
    if (next.size > 60 * 1024 * 1024) {
      setUploadFile(null);
      setRunState("error");
      setError("This photograph is larger than 60 MB. Please choose a smaller image.");
      return;
    }
    setUploadFile(next);
    setPreviewUrl(URL.createObjectURL(next));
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
      if (!res.ok) throw new Error(body.error ?? "Could not analyse this photograph.");
      setResult(body as AnalysisResult);
      setRunState("done");
      setTimeout(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
    } catch (err) {
      setRunState("error");
      setError(
        err instanceof Error
          ? err.message
          : "ARANYA could not analyse this photograph. Make sure ARANYA was launched with start_aranya.bat.",
      );
    } finally {
      setBusyId(null);
    }
  };

  const uploadDisabledReason = offline
    ? "Local analysis server is offline — launch ARANYA with start_aranya.bat."
    : detectorReady === false
      ? "MegaDetector is unavailable — launch ARANYA with start_aranya.bat."
      : !uploadFile
        ? "Select a JPG or PNG photograph first."
        : busyId !== null
          ? "Another analysis is currently running."
          : "";
  const canAnalyseUpload = !uploadDisabledReason;

  return (
    <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 sm:py-14 lg:px-8">
      {/* HERO HEADER */}
      <section className="overflow-hidden rounded-3xl border border-forest/15 bg-forest text-ivory shadow-card">
        <div className="grid items-center gap-8 lg:grid-cols-12">
          <div className="p-7 sm:p-10 lg:col-span-7">
            <span className="inline-flex items-center gap-2 rounded-full border border-amber/50 bg-amber/15 px-3.5 py-1 text-xs font-semibold text-[#F5DBAA]">
              <Camera className="h-3.5 w-3.5" aria-hidden="true" />
              Wildlife Photograph Investigation
            </span>
            <h1 className="mt-5 font-serif text-4xl font-semibold leading-tight text-white sm:text-5xl">
              Discover what wildlife or activity appears in a camera-trap photograph.
            </h1>
            <p className="mt-4 max-w-2xl text-base leading-relaxed text-sage/90 sm:text-lg">
              Try a verified camera-trap photograph below or upload your own JPG/PNG photo. ARANYA
              spots animals, people, and vehicles live on this computer — honestly noting what the
              model cannot establish.
            </p>
            <div className="mt-6 flex flex-wrap items-center gap-3 text-xs">
              {offline ? (
                <span className="rounded-full border border-rust/50 bg-rust-soft px-3.5 py-1.5 font-semibold text-rust">
                  Local analysis server is offline — launch with start_aranya.bat
                </span>
              ) : detectorReady ? (
                <span className="rounded-full border border-moss/60 bg-moss/30 px-3.5 py-1.5 font-semibold text-white">
                  ● Wildlife detection ready (MegaDetector V6 — finds boxes only)
                </span>
              ) : detectorReady === false ? (
                <span className="rounded-full border border-amber/60 bg-amber/20 px-3.5 py-1.5 font-semibold text-[#F5DBAA]">
                  Photo detector unavailable — launch with start_aranya.bat
                </span>
              ) : null}
            </div>
          </div>
          <div className="hidden h-full lg:col-span-5 lg:block">
            <img
              src="/art/card_photo.jpg"
              alt="Quiet forest clearing at twilight framed by tropical foliage"
              className="h-full min-h-[300px] w-full object-cover"
            />
          </div>
        </div>
      </section>

      {/* HONEST SPECIES-MATCHING LIMITATION BANNER */}
      {!speciesReady ? (
        <div className="mt-6 flex items-start gap-3 rounded-2xl border border-amber/50 bg-amber-soft px-5 py-4 text-sm text-[#5B4112]">
          <Info className="mt-0.5 h-5 w-5 shrink-0 text-amber" aria-hidden="true" />
          <p>
            <strong>Important transparency note:</strong> MegaDetector detects{" "}
            <strong>animals, people, and vehicles only</strong> — it never names animal species.
            Automatic photo species matching (BioCLIP 2) is currently deferred on this computer
            because it needs more free memory than is available right now. ARANYA never fakes or
            guesses a species name.
          </p>
        </div>
      ) : null}

      {/* TRY A SAMPLE */}
      <section className="mt-12">
        <p className="text-xs font-bold uppercase tracking-[0.16em] text-moss">
          Step 1 · Real camera-trap previews
        </p>
        <h2 className="mt-1 font-serif text-3xl font-semibold text-forest">
          Try a verified camera-trap photograph
        </h2>
        <p className="mt-2 max-w-2xl text-sm text-ink-muted">
          These real photographs come from the Caltech Camera Traps dataset (California and US
          Southwest fauna). Click <strong>Analyse photograph</strong> to run live detection.
        </p>

        {offline ? (
          <div className="mt-6 rounded-2xl border border-rust/40 bg-rust-soft px-5 py-4 text-sm text-rust">
            Sample photographs require the local ARANYA server. Double-click{" "}
            <strong>start_aranya.bat</strong> and open <code>http://127.0.0.1:8000/#/photo</code>.
          </div>
        ) : null}

        {!offline && samples.length === 0 ? (
          <div className="mt-6 rounded-2xl border border-amber/50 bg-amber-soft px-5 py-4 text-sm text-[#5B4112]">
            <p>
              Curated CCT20 sample photographs are not installed in <code>data/images/raw/</code> on
              this computer. Follow <code>README.md</code> to download them, upload your own{" "}
              <strong>JPG or PNG</strong> photograph below, or inspect genuine saved Phase 6 results.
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
              Saved Phase 6 image results — NOT live AI inference
            </p>
            <ul className="mt-3 divide-y divide-sage-border text-sm">
              {savedDemos.map((d) => (
                <li key={d.id} className="flex flex-wrap items-center justify-between gap-2 py-2">
                  <span className="font-mono text-xs text-forest">{d.id}</span>
                  <span className="rounded-full bg-sage px-2.5 py-0.5 text-xs font-semibold text-forest">{d.verdict}</span>
                  <span className="text-xs text-ink-muted">{d.possible_match ? `possible match: ${d.possible_match}` : "no confirmed species"}</span>
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        <div className="mt-8 grid gap-6 md:grid-cols-3">
          {samples.map((s) => {
            const meta = PHOTO_META[s.id] ?? {
              title: s.label,
              badge: "Sample",
              badgeCls: "bg-sage text-forest border-sage-border",
              explains: s.description,
            };
            const isBusy = busyId === s.id;
            const imgBroken = Boolean(imgErrors[s.id]);
            return (
              <article
                key={s.id}
                className="flex flex-col justify-between overflow-hidden rounded-2xl border border-sage-border bg-white shadow-card transition hover:border-moss/50"
              >
                <div>
                  <div className="relative h-52 overflow-hidden bg-forest-deep">
                    {imgBroken ? (
                      <div className="flex h-full flex-col items-center justify-center px-4 text-center text-xs text-sage/85">
                        <AlertCircle className="mb-2 h-6 w-6 text-amber" aria-hidden="true" />
                        <span>Could not load sample image from local server.</span>
                        <span className="mt-1 text-[11px] text-sage/65">Start with start_aranya.bat</span>
                      </div>
                    ) : (
                      <img
                        src={`/api/sample-media?id=${encodeURIComponent(s.id)}`}
                        alt={meta.title}
                        onError={() => setImgErrors((prev) => ({ ...prev, [s.id]: true }))}
                        className="h-full w-full object-cover"
                      />
                    )}
                    <span className={`absolute left-3 top-3 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold shadow-sm ${meta.badgeCls}`}>
                      {meta.badge}
                    </span>
                  </div>
                  <div className="p-5">
                    <h3 className="font-serif text-xl font-semibold text-forest">{meta.title}</h3>
                    <p className="mt-2 text-sm leading-relaxed text-ink-muted">{meta.explains}</p>
                  </div>
                </div>
                <div className="border-t border-sage-border bg-ivory/60 px-5 py-3.5">
                  <button
                    type="button"
                    disabled={offline || !detectorReady || busyId !== null}
                    onClick={() => void analyseSample(s)}
                    className="inline-flex w-full items-center justify-center gap-2 rounded-full bg-forest px-4 py-2 text-xs font-semibold text-white hover:bg-moss disabled:cursor-not-allowed disabled:bg-sage-border disabled:text-ink-muted"
                  >
                    <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                    {isBusy ? "Analysing…" : "Analyse photograph"}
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
              Or use your own image
            </p>
            <h2 className="mt-1 font-serif text-3xl font-semibold text-forest">
              Upload your own photograph
            </h2>
            <p className="mt-2 text-sm text-ink-muted">
              Supported formats: <strong>JPG and PNG</strong> (up to 60 MB). Your photograph stays
              strictly on this computer.
            </p>

            <label
              htmlFor="photo-upload"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleChooseFile(e.dataTransfer.files?.[0] ?? null);
              }}
              className="mt-6 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-sage-border bg-ivory/60 px-6 py-10 text-center transition hover:border-moss hover:bg-sage/40"
            >
              {previewUrl ? (
                <img src={previewUrl} alt="Selected photograph preview" className="mb-3 max-h-48 rounded-xl border border-sage-border object-contain" />
              ) : (
                <Upload className="h-8 w-8 text-moss" aria-hidden="true" />
              )}
              <span className="text-sm font-semibold text-forest">
                {uploadFile ? uploadFile.name : "Click or drag a wildlife or camera-trap photograph here"}
              </span>
              <span className="mt-1 text-xs text-ink-muted">
                {uploadFile
                  ? `${(uploadFile.size / 1024).toFixed(0)} KB · selected`
                  : "Daylight and infrared trail-camera photographs both work"}
              </span>
              <input
                id="photo-upload"
                type="file"
                accept=".jpg,.jpeg,.png"
                className="sr-only"
                onChange={(e) => {
                  handleChooseFile(e.target.files?.[0] ?? null);
                  e.currentTarget.value = "";
                }}
              />
            </label>

            <div className="mt-5 flex flex-wrap items-center gap-4">
              <button
                type="button"
                disabled={!canAnalyseUpload}
                onClick={() => void analyseUpload()}
                className={`inline-flex items-center gap-2 rounded-full px-6 py-2.5 text-sm font-semibold transition ${
                  canAnalyseUpload
                    ? "bg-forest text-white shadow-sm hover:bg-moss"
                    : "cursor-not-allowed border border-sage-border bg-sage text-ink-muted"
                }`}
              >
                <Sparkles className="h-4 w-4" aria-hidden="true" />
                {busyId === "upload" ? "Analysing…" : "Analyse my photograph"}
              </button>

              {busyId === "upload" ? (
                <span className="text-xs font-semibold text-moss" role="status">
                  Scanning with MegaDetector on this computer…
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
              What this photo check can — and cannot — tell you
            </h3>
            <ul className="mt-4 space-y-3 text-sm text-ink-muted">
              <li><strong className="text-forest">Can detect:</strong> Whether an animal, person, or vehicle appears in frame, and where it is located.</li>
              <li><strong className="text-forest">Checks image clarity:</strong> Flags blur, darkness, or cropped edges that reduce reliability.</li>
              <li><strong className="text-forest">Cannot name species:</strong> MegaDetector is a wildlife detector only — never a species classifier.</li>
              <li><strong className="text-forest">Never overclaims:</strong> Blank detections do not prove no wildlife lives there.</li>
            </ul>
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
        {result ? <PlainResultView result={result} /> : null}
      </div>

      {/* NEXT STEP */}
      <div className="mt-12 flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-sage-border bg-sage/50 px-6 py-5">
        <p className="text-sm text-forest">
          Explore precomputed Phase 6 photo verdicts or see how ARANYA tracks population trends.
        </p>
        <div className="flex flex-wrap gap-3">
          <Link to="/mission02" className="inline-flex items-center gap-1.5 rounded-full border border-sage-border bg-white px-4 py-2 text-xs font-semibold text-forest hover:bg-sage">
            View precomputed archive <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
          <Link to="/big-picture" className="inline-flex items-center gap-1.5 rounded-full bg-forest px-4 py-2 text-xs font-semibold text-white hover:bg-moss">
            Population trends (synthetic) <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>
      </div>
    </div>
  );
}
