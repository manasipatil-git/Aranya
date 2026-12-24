import { ArrowRight, AudioLines, Camera, Compass, EyeOff, ShieldCheck, Trees } from "lucide-react";
import { Link } from "react-router-dom";

export function HomePage() {
  return (
    <div>
      {/* HERO — ATMOSPHERIC, SIMPLE, UNMISTAKABLE */}
      <section className="relative overflow-hidden bg-forest-deep text-ivory">
        <img
          src="/art/hero_canopy.jpg"
          alt="Misty Western Ghats mountain rainforest canopy at dawn"
          className="absolute inset-0 h-full w-full object-cover opacity-55"
        />
        <div className="absolute inset-0 bg-gradient-to-r from-forest-deep/95 via-forest-deep/80 to-forest/40" />

        <div className="relative mx-auto max-w-7xl px-4 py-20 sm:px-6 sm:py-28 lg:px-8">
          <div className="max-w-3xl">
            <span className="inline-flex items-center gap-2 rounded-full border border-amber/55 bg-amber/15 px-4 py-1.5 text-xs font-semibold uppercase tracking-[0.14em] text-[#F5DBAA]">
              <Trees className="h-3.5 w-3.5" aria-hidden="true" />
              ARANYA · Wildlife Discovery &amp; Conservation Intelligence
            </span>
            <h1 className="mt-6 font-serif text-4xl font-semibold leading-[1.06] tracking-tight text-white sm:text-6xl">
              Beyond Detection.
              <br />
              Towards Ecological Truth.
            </h1>
            <p className="mt-6 max-w-2xl text-lg leading-relaxed text-sage sm:text-xl">
              ARANYA helps researchers discover wildlife, evaluate evidence, investigate unusual
              patterns, and make better conservation decisions.
            </p>
            <p className="mt-3 text-sm text-[#E7C98A]">
              Try a real bird recording, scan a camera-trap photograph, or explore why species can
              seem to disappear from monitoring records.
            </p>
          </div>
        </div>
      </section>

      {/* EVALUATOR QUICK-START GUIDE */}
      <section className="mx-auto max-w-7xl px-4 pt-12 sm:px-6 lg:px-8">
        <div className="rounded-2xl border border-moss/30 bg-white p-6 shadow-card sm:p-7">
          <p className="text-xs font-bold uppercase tracking-[0.16em] text-moss">
            Evaluator quick-start · Test in 60 seconds
          </p>
          <div className="mt-4 grid gap-4 text-sm text-ink-muted md:grid-cols-3">
            <div className="rounded-xl border border-sage-border bg-ivory/70 p-4">
              <strong className="text-forest">1 · Bird Audio</strong>
              <p className="mt-1">Open <Link to="/audio" className="font-semibold text-forest underline">Bird Audio</Link>, play a sample or upload WAV/OGG/MP3 (requires BirdNET weights, auto-downloaded by <code>start_aranya.bat</code>).</p>
            </div>
            <div className="rounded-xl border border-sage-border bg-ivory/70 p-4">
              <strong className="text-forest">2 · Wildlife Photo</strong>
              <p className="mt-1">Open <Link to="/photo" className="font-semibold text-forest underline">Photos</Link> to scan a camera-trap frame or upload JPG/PNG (MegaDetector finds boxes only — never species ID).</p>
            </div>
            <div className="rounded-xl border border-sage-border bg-ivory/70 p-4">
              <strong className="text-forest">3 · No Downloads Needed</strong>
              <p className="mt-1">Open <Link to="/mission02" className="font-semibold text-forest underline">Mission 02 Archive</Link> or <Link to="/big-picture" className="font-semibold text-forest underline">Population Trends</Link> (synthetic) immediately — all precomputed JSONs are included in Git.</p>
            </div>
          </div>
        </div>
      </section>

      {/* THREE LARGE VISUAL INVESTIGATION ENTRY POINTS */}
      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-20 lg:px-8">
        <div className="max-w-2xl">
          <p className="text-xs font-bold uppercase tracking-[0.18em] text-moss">
            What would you like to investigate?
          </p>
          <h2 className="mt-2 font-serif text-3xl font-semibold text-forest sm:text-4xl">
            Choose an investigation path
          </h2>
          <p className="mt-3 text-base leading-relaxed text-ink-muted">
            No technical background required. Every path includes ready-to-try examples and
            plain-English explanations.
          </p>
        </div>

        <div className="mt-10 grid gap-7 lg:grid-cols-3">
          {/* A. BIRD RECORDING */}
          <Link
            to="/audio"
            className="group flex flex-col overflow-hidden rounded-3xl border border-sage-border bg-white shadow-card transition hover:-translate-y-0.5 hover:border-moss/60 hover:shadow-lg"
          >
            <div className="relative h-56 overflow-hidden bg-forest">
              <img
                src="/art/card_audio.jpg"
                alt="Songbird perched on a mossy forest branch"
                className="h-full w-full object-cover transition duration-500 group-hover:scale-105"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-forest-deep/75 via-transparent to-transparent" />
              <span className="absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full bg-forest/90 px-3 py-1 text-[11px] font-semibold text-white">
                <AudioLines className="h-3.5 w-3.5 text-amber" aria-hidden="true" />
                Live audio AI
              </span>
            </div>
            <div className="flex flex-1 flex-col justify-between p-7">
              <div>
                <h3 className="font-serif text-2xl font-semibold text-forest">
                  Analyse a Bird Recording
                </h3>
                <p className="mt-2.5 text-sm leading-relaxed text-ink-muted">
                  Listen to ready-made bird calls or upload your own recording. ARANYA highlights
                  possible callers, checks evidence carefully, and explains uncertainty honestly.
                </p>
              </div>
              <span className="mt-6 inline-flex items-center gap-2 text-sm font-semibold text-forest group-hover:text-moss">
                Start bird audio check <ArrowRight className="h-4 w-4 transition group-hover:translate-x-1" aria-hidden="true" />
              </span>
            </div>
          </Link>

          {/* B. WILDLIFE PHOTOGRAPH */}
          <Link
            to="/photo"
            className="group flex flex-col overflow-hidden rounded-3xl border border-sage-border bg-white shadow-card transition hover:-translate-y-0.5 hover:border-moss/60 hover:shadow-lg"
          >
            <div className="relative h-56 overflow-hidden bg-forest">
              <img
                src="/art/card_photo.jpg"
                alt="Quiet tropical forest clearing at twilight"
                className="h-full w-full object-cover transition duration-500 group-hover:scale-105"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-forest-deep/75 via-transparent to-transparent" />
              <span className="absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full bg-forest/90 px-3 py-1 text-[11px] font-semibold text-white">
                <Camera className="h-3.5 w-3.5 text-amber" aria-hidden="true" />
                Live photo detector
              </span>
            </div>
            <div className="flex flex-1 flex-col justify-between p-7">
              <div>
                <h3 className="font-serif text-2xl font-semibold text-forest">
                  Analyse a Wildlife Photograph
                </h3>
                <p className="mt-2.5 text-sm leading-relaxed text-ink-muted">
                  Spot animals, people, or vehicles in camera-trap photos — without claiming to name
                  species when the local model cannot establish them.
                </p>
              </div>
              <span className="mt-6 inline-flex items-center gap-2 text-sm font-semibold text-forest group-hover:text-moss">
                Start photo check <ArrowRight className="h-4 w-4 transition group-hover:translate-x-1" aria-hidden="true" />
              </span>
            </div>
          </Link>

          {/* C. WILDLIFE POPULATION CHANGES (MISSION 12) */}
          <Link
            to="/big-picture"
            className="group flex flex-col overflow-hidden rounded-3xl border border-amber/40 bg-white shadow-card transition hover:-translate-y-0.5 hover:border-amber hover:shadow-lg"
          >
            <div className="relative h-56 overflow-hidden bg-forest">
              <img
                src="/art/card_population.jpg"
                alt="Misty rolling mountain ridges representing unseen wildlife ecosystems"
                className="h-full w-full object-cover transition duration-500 group-hover:scale-105"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-forest-deep/75 via-transparent to-transparent" />
              <span className="absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full bg-amber px-3 py-1 text-[11px] font-semibold text-forest-deep">
                <Compass className="h-3.5 w-3.5" aria-hidden="true" />
                Synthetic demonstration
              </span>
            </div>
            <div className="flex flex-1 flex-col justify-between p-7">
              <div>
                <h3 className="font-serif text-2xl font-semibold text-forest">
                  Investigate Wildlife Population Changes
                </h3>
                <p className="mt-2.5 text-sm leading-relaxed text-ink-muted">
                  Has wildlife truly disappeared — or did monitoring systems stop detecting it
                  properly? Explore a synthetic 120-site conservation investigation.
                </p>
              </div>
              <span className="mt-6 inline-flex items-center gap-2 text-sm font-semibold text-[#6D4C12] group-hover:text-forest">
                Explore population trends <ArrowRight className="h-4 w-4 transition group-hover:translate-x-1" aria-hidden="true" />
              </span>
            </div>
          </Link>
        </div>
      </section>

      {/* SIMPLE EXPLANATION — WHY ARANYA MATTERS */}
      <section className="border-y border-sage-border bg-sage/55">
        <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8">
          <div className="grid gap-8 md:grid-cols-3">
            <article className="rounded-2xl border border-sage-border bg-white p-7 shadow-card">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-xl bg-forest text-ivory">
                <ShieldCheck className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="mt-5 font-serif text-xl font-semibold text-forest">
                Evidence before claims
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                Instead of jumping straight to "new species discovered", ARANYA checks sound clarity,
                false triggers, and independent evidence first.
              </p>
            </article>

            <article className="rounded-2xl border border-sage-border bg-white p-7 shadow-card">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-xl bg-moss text-ivory">
                <EyeOff className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="mt-5 font-serif text-xl font-semibold text-forest">
                Honest about uncertainty
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                Silence from a sensor does not prove wildlife is gone, and similarity scores are
                never presented as probabilities of truth.
              </p>
            </article>

            <article className="rounded-2xl border border-sage-border bg-white p-7 shadow-card">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-xl bg-amber-soft text-[#6D4C12]">
                <Compass className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="mt-5 font-serif text-xl font-semibold text-forest">
                Runs offline on this laptop
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted">
                No cloud APIs and no data leaving your computer. Real field archives and synthetic
                demonstrations are kept strictly separate.
              </p>
            </article>
          </div>
        </div>
      </section>

      {/* FOR JUDGES & REVIEWERS */}
      <section className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
        <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-sage-border bg-white px-6 py-5 shadow-card">
          <div>
            <p className="text-xs font-bold uppercase tracking-[0.14em] text-moss">
              For competition judges &amp; researchers
            </p>
            <p className="mt-1 text-sm text-ink-muted">
              Inspect the full archived evidence ledger, batch discovery lab, or conservation
              expedition planner.
            </p>
          </div>
          <div className="flex flex-wrap gap-3">
            <Link to="/mission02" className="rounded-full border border-sage-border bg-ivory px-4 py-2 text-xs font-semibold text-forest hover:bg-sage">
              Precomputed Archive (Mission 02)
            </Link>
            <Link to="/lab" className="rounded-full border border-sage-border bg-ivory px-4 py-2 text-xs font-semibold text-forest hover:bg-sage">
              Full Evidence Lab
            </Link>
            <Link to="/investigate" className="rounded-full bg-forest px-4 py-2 text-xs font-semibold text-white hover:bg-moss">
              Expedition Planner (Synthetic)
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
