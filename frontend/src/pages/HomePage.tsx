import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  Binoculars,
  Compass,
  EyeOff,
  FileSearch,
  Layers,
  MapPin,
  Radar,
  ShieldCheck,
  Trees,
} from "lucide-react";
import { useEffect, useState } from "react";
import { LinkButton } from "../components/ui/Button";
import { DisclosurePanel } from "../components/ui/DisclosurePanel";
import { ErrorState } from "../components/ui/ErrorState";
import { InfoTooltip } from "../components/ui/InfoTooltip";
import { LoadingState } from "../components/ui/LoadingState";
import { SectionHeading } from "../components/ui/SectionHeading";
import { StatCard } from "../components/ui/StatCard";
import { StatusBadge } from "../components/ui/StatusBadge";
import { WarningBanner } from "../components/ui/WarningBanner";
import { loadFoundationData, type FoundationPayload } from "../data/loader";

const fadeUp = {
  initial: { opacity: 1, y: 10 },
  whileInView: { opacity: 1, y: 0 },
  viewport: { once: true, amount: 0.1 },
  transition: { duration: 0.35, ease: "easeOut" },
} as const;

export function HomePage() {
  const [payload, setPayload] = useState<FoundationPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    setError(null);
    loadFoundationData()
      .then((res) => {
        setPayload(res);
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : "Failed to load local metadata.");
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  const kpis = payload?.summary.kpis;

  return (
    <div>
      {/* SECTION A — HERO */}
      <section className="hero-canopy relative overflow-hidden text-ivory">
        {/* Local inline SVG topographic canopy contours (zero external assets) */}
        <svg
          aria-hidden="true"
          viewBox="0 0 1440 620"
          preserveAspectRatio="xMidYMid slice"
          className="pointer-events-none absolute inset-0 h-full w-full opacity-[0.14]"
        >
          <g fill="none" stroke="#E8EFE4" strokeWidth="1.2">
            <path d="M-80 420 C240 280, 480 490, 820 330 C1120 190, 1290 290, 1520 160" />
            <path d="M-80 465 C260 325, 500 535, 840 375 C1140 235, 1310 335, 1520 205" />
            <path d="M-80 510 C280 370, 520 580, 860 420 C1160 280, 1330 380, 1520 250" />
            <path d="M-80 375 C220 235, 460 445, 800 285 C1100 145, 1270 245, 1520 115" />
            <path d="M-80 330 C200 190, 440 400, 780 240 C1080 100, 1250 200, 1520 70" />
            <circle cx="1160" cy="210" r="110" />
            <circle cx="1160" cy="210" r="165" strokeDasharray="4 6" />
            <circle cx="1160" cy="210" r="230" opacity="0.6" />
          </g>
        </svg>

        <div className="relative mx-auto max-w-7xl px-4 py-20 sm:px-6 sm:py-28 lg:px-8 lg:py-32">
          <div className="max-w-3xl">
            <StatusBadge
              label="OOTY HACKS 2026 · Dual-Mission Offline Platform"
              tone="amber"
            />
            <h1 className="mt-6 font-serif text-4xl font-semibold leading-[1.08] tracking-tight text-white sm:text-5xl lg:text-6xl">
              BEYOND DETECTION.
              <br />
              TOWARDS ECOLOGICAL TRUTH.
            </h1>
            <p className="mt-6 max-w-2xl text-lg leading-relaxed text-sage sm:text-xl">
              ARANYA brings together two strictly independent biodiversity missions:
              live wildlife evidence falsification and synthetic population-monitoring
              intelligence.
            </p>
            <p className="mt-3 text-sm font-medium tracking-wide text-amber/95">
              Discover what is truly disappearing, not merely what is no longer being detected.
            </p>

            <div className="mt-10 flex flex-wrap items-center gap-4">
              <LinkButton to="/mission02" variant="primary" className="bg-amber text-forest-deep border-amber hover:bg-[#DFB564] hover:border-[#DFB564]">
                Open Mission 02 (Evidence &amp; Lab)
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </LinkButton>
              <LinkButton to="/big-picture" variant="secondary" className="border-white/35 bg-white/10 text-white hover:bg-white/20">
                Explore Mission 12 (Synthetic)
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </LinkButton>
              <LinkButton to="/lab" variant="secondary" className="border-white/40 bg-transparent text-white hover:bg-white/15">
                Try Live Evidence Lab (Mission 02)
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </LinkButton>
            </div>
          </div>
        </div>
      </section>

      {/* TWO MISSIONS — CLEARLY SEPARATED */}
      <section className="mx-auto max-w-7xl px-4 pt-14 sm:px-6 sm:pt-16 lg:px-8">
        <SectionHeading
          eyebrow="Two Independent Missions"
          title="Real wildlife evidence and synthetic monitoring stay strictly separated"
          subtitle="ARANYA never fuses Mission 02 field evidence with Mission 12 synthetic simulations. Choose the mission you want to inspect below."
        />

        <div className="mt-8 grid gap-6 lg:grid-cols-2">
          <article className="flex flex-col justify-between rounded-3xl border border-moss/35 bg-white p-7 shadow-card sm:p-8">
            <div>
              <StatusBadge label="Mission 02 · Real evidence & live analysis" tone="forest" />
              <h2 className="mt-4 font-serif text-3xl font-semibold text-forest">
                Beyond the Canopy
              </h2>
              <p className="mt-3 text-sm leading-relaxed text-ink-muted sm:text-base">
                Live wildlife evidence analysis and Phase 6 conservative falsification checks.
                Runs BirdNET v2.4 audio inference and MegaDetector V6 image detection locally,
                while keeping Western Ghats audio and CCT20 camera-trap records strictly separate.
              </p>
              <p className="mt-3 text-xs leading-relaxed text-ink-muted">
                Similarity clusters are never claimed as confirmed new species. When BioCLIP 2 is
                unavailable locally, image detection still runs and the missing encoder is reported
                explicitly.
              </p>
            </div>
            <div className="mt-6 flex flex-wrap gap-3">
              <LinkButton to="/mission02" variant="primary">
                Mission 02 Overview
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </LinkButton>
              <LinkButton to="/lab" variant="secondary">
                Open Live Evidence Lab
              </LinkButton>
            </div>
          </article>

          <article className="flex flex-col justify-between rounded-3xl border border-amber/45 bg-amber-soft/35 p-7 shadow-card sm:p-8">
            <div>
              <StatusBadge label="Mission 12 · Synthetic monitoring (is_synthetic = true)" tone="amber" />
              <h2 className="mt-4 font-serif text-3xl font-semibold text-forest">
                The Ghost Population
              </h2>
              <p className="mt-3 text-sm leading-relaxed text-ink-muted sm:text-base">
                Synthetic monitoring and biodiversity intelligence: 4-wave dynamic occupancy
                modelling, exact Sensor Shadow Index, and a resource-constrained 30-unit
                field-verification plan separating detection failure from ecological change.
              </p>
              <p className="mt-3 text-xs leading-relaxed text-ink-muted">
                Detector outputs carry <code>is_synthetic = true</code>. Validation (<code>CAL</code>)
                and blind estimation (<code>BLIND</code>) remain strictly disjoint with zero hidden
                ground-truth access.
              </p>
            </div>
            <div className="mt-6 flex flex-wrap gap-3">
              <LinkButton to="/big-picture" variant="primary">
                The Big Picture
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </LinkButton>
              <LinkButton to="/investigate" variant="secondary">
                Expedition Plan
              </LinkButton>
            </div>
          </article>
        </div>
      </section>

      {/* SECTION B — THE SCALE OF DISCOVERY (MISSION 12) */}
      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-20 lg:px-8">
        <SectionHeading
          eyebrow="Mission 12 · The Scale of Discovery (Synthetic)"
          title="One landscape, examined with scientific discipline"
          subtitle="ARANYA analyses repeated synthetic acoustic and camera-trap surveys across three distinct ecological regions while keeping validation and blind evaluation strictly separate."
        />

        <div className="mt-10">
          {loading ? (
            <LoadingState message="Loading verified local summary metadata…" />
          ) : error ? (
            <ErrorState message={error} onRetry={load} />
          ) : kpis ? (
            <motion.div
              {...fadeUp}
              className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4"
            >
              <StatCard
                label="Monitoring Sites"
                value={kpis.total_sites}
                helper={`${kpis.cal_sites} validation · ${kpis.blind_sites} blind`}
                icon={MapPin}
              />
              <StatCard
                label="Species Tracked"
                value={kpis.species}
                helper="Birds, mammals & amphibians"
                icon={Trees}
              />
              <StatCard
                label="Ecological Regions"
                value={kpis.regions}
                helper="Central, North & South"
                icon={Compass}
              />
              <StatCard
                label="Monitoring Waves"
                value={kpis.waves}
                helper="Repeated seasonal observations"
                icon={Layers}
              />
            </motion.div>
          ) : null}
        </div>
      </section>

      {/* SECTION C — THE CENTRAL QUESTION */}
      <section className="border-y border-sage-border bg-sage/55">
        <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-20 lg:px-8">
          <SectionHeading
            align="center"
            eyebrow="The Central Question"
            title="Are species disappearing? Or are we simply failing to detect them?"
            subtitle="Every wildlife dataset passes through three separate layers. Confusing them can turn quiet sensors into false extinction alarms — or turn noisy software into phantom recoveries."
          />

          <motion.div {...fadeUp} className="mt-12 grid gap-6 md:grid-cols-3">
            <article className="rounded-2xl border border-sage-border bg-white p-7 shadow-card">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-xl bg-forest text-ivory">
                <Trees className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="mt-5 font-serif text-2xl font-semibold text-forest">
                1. What exists in nature
              </h3>
              <p className="mt-3 text-base leading-relaxed text-ink-muted">
                The real ecological state — whether a species genuinely lives in a patch of
                forest during a given season.{" "}
                <InfoTooltip
                  label="Occupancy"
                  explanation="Occupancy measures the likelihood a species is present at a site — not the total number of individual animals."
                />
              </p>
            </article>

            <article className="rounded-2xl border border-sage-border bg-white p-7 shadow-card">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-xl bg-moss text-ivory">
                <Radar className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="mt-5 font-serif text-2xl font-semibold text-forest">
                2. What equipment detects
              </h3>
              <p className="mt-3 text-base leading-relaxed text-ink-muted">
                Microphones and cameras operate under rain, darkness, wind, software updates,
                and missed survey hours. Quiet animals go unheard; noise triggers false alarms.
              </p>
            </article>

            <article className="rounded-2xl border border-sage-border bg-white p-7 shadow-card">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-xl bg-amber-soft text-[#6D4C12]">
                <FileSearch className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="mt-5 font-serif text-2xl font-semibold text-forest">
                3. What records report
              </h3>
              <p className="mt-3 text-base leading-relaxed text-ink-muted">
                Raw logs reflect only what sensors happened to capture — never ecological
                truth directly. Without correcting for error, trends can mislead decisions.
              </p>
            </article>
          </motion.div>
        </div>
      </section>

      {/* SECTION D — THE ARANYA APPROACH */}
      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-20 lg:px-8">
        <SectionHeading
          eyebrow="The ARANYA Approach"
          title="Three disciplined steps from raw sound to real action"
          subtitle="Built to assist conservation scientists honestly — separating what the evidence supports from what still requires boots on the ground."
        />

        <motion.div {...fadeUp} className="mt-12 grid gap-6 lg:grid-cols-3">
          {[
            {
              step: "01",
              title: "DETECT",
              icon: Activity,
              body: "Understand what monitoring systems actually observe — separating valid survey effort from empty hours, missing records, and sensor error codes.",
            },
            {
              step: "02",
              title: "CHALLENGE",
              icon: EyeOff,
              body: "Test whether unusual patterns could reflect missed detections, false alarms, or monitoring blind spots before drawing any ecological conclusion.",
            },
            {
              step: "03",
              title: "ACT",
              icon: Binoculars,
              body: "Prioritise where limited field-verification resources can resolve the most uncertainty and produce the highest scientific value.",
            },
          ].map(({ step, title, icon: Icon, body }) => (
            <div
              key={step}
              className="flex flex-col rounded-2xl border border-sage-border bg-white p-8 shadow-card"
            >
              <div className="flex items-center justify-between">
                <span className="tabular-nums font-serif text-3xl font-semibold text-amber">
                  {step}
                </span>
                <span className="flex h-10 w-10 items-center justify-center rounded-full bg-sage text-forest">
                  <Icon className="h-5 w-5" aria-hidden="true" />
                </span>
              </div>
              <h3 className="mt-6 text-sm font-bold uppercase tracking-[0.18em] text-forest">
                {title}
              </h3>
              <p className="mt-3 text-base leading-relaxed text-ink-muted">{body}</p>
            </div>
          ))}
        </motion.div>
      </section>

      {/* SECTION E — EXPEDITION PREVIEW */}
      <section className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8">
        <div className="overflow-hidden rounded-3xl border border-forest/15 bg-forest px-6 py-12 text-ivory shadow-card sm:px-12 sm:py-16">
          <div className="grid items-center gap-10 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <StatusBadge label="Field Verification Planning" tone="amber" />
              <h2 className="mt-5 font-serif text-3xl font-semibold leading-tight text-white sm:text-4xl">
                Where should conservation teams investigate next?
              </h2>
              <p className="mt-4 max-w-2xl text-base leading-relaxed text-sage/90 sm:text-lg">
                Real field teams operate under strict resource budgets. ARANYA uses exact
                mathematical optimisation to highlight the most informative sites across
                every region — turning model uncertainty into a practical field plan.
              </p>
              <p className="mt-3 text-sm text-sage/80">
                No GPS coordinates are fabricated. The upcoming interactive planner presents
                an honest schematic regional view derived strictly from supplied site attributes.
              </p>
            </div>

            <div className="lg:col-span-5">
              <div className="rounded-2xl border border-white/15 bg-white/5 p-6 backdrop-blur-sm">
                <p className="text-xs font-semibold uppercase tracking-[0.16em] text-amber">
                  Verified Planning Constraints
                </p>
                <dl className="mt-5 space-y-4 text-sm">
                  <div className="flex items-center justify-between border-b border-white/10 pb-3">
                    <dt className="text-sage/85">Field-verification budget</dt>
                    <dd className="tabular-nums font-semibold text-white">
                      {kpis ? `${kpis.field_budget_units} resource units` : "30 resource units"}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between border-b border-white/10 pb-3">
                    <dt className="text-sage/85">Regional representation</dt>
                    <dd className="font-semibold text-white">At least 2 sites per region</dd>
                  </div>
                  <div className="flex items-center justify-between">
                    <dt className="text-sage/85">Partition policy</dt>
                    <dd className="font-semibold text-white">CAL &amp; BLIND kept separate</dd>
                  </div>
                </dl>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION F — SCIENTIFIC TRANSPARENCY */}
      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-20 lg:px-8">
        <SectionHeading
          eyebrow="Scientific Transparency"
          title="Honest boundaries build real trust"
          subtitle="ARANYA refuses to blur verified findings with assumptions. Every future screen keeps four evidence categories clearly separated."
        />

        <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {[
            {
              title: "Validated Results",
              badge: "Benchmark Verified",
              tone: "forest" as const,
              text: "Reproducible calculations checked against held-out validation sites and independent audits.",
            },
            {
              title: "Model-Dependent Estimates",
              badge: "Statistical Output",
              tone: "sage" as const,
              text: "Occupancy probabilities, status labels, and uncertainty intervals generated from trained models.",
            },
            {
              title: "Assumption-Dependent",
              badge: "Scenario Input",
              tone: "amber" as const,
              text: "Field-verification accuracy rates and abstract visit costs evaluated across sensitivity checks.",
            },
            {
              title: "Needs Field Verification",
              badge: "Open Question",
              tone: "rust" as const,
              text: "Hidden blind-site accuracy and past-season presence cannot be proven without field evidence.",
            },
          ].map((item) => (
            <div
              key={item.title}
              className="rounded-2xl border border-sage-border bg-white p-6 shadow-card"
            >
              <StatusBadge label={item.badge} tone={item.tone} />
              <h3 className="mt-4 font-serif text-xl font-semibold text-forest">
                {item.title}
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted">{item.text}</p>
            </div>
          ))}
        </div>

        <div className="mt-8 space-y-4">
          <WarningBanner tone="amber" title="Read-only foundation verified against local exports">
            This Stage 3 foundation loads only lightweight local metadata (<code>manifest.json</code> and{" "}
            <code>summary.json</code>) to verify connectivity without pulling full 2,400-record ledgers on
            initial load. Zero remote resources are requested.
          </WarningBanner>

          {payload ? (
            <DisclosurePanel
              title="Provenance & safety metadata (loaded locally)"
              subtitle={`Exporter v${payload.manifest.exporter_version} · ${payload.manifest.export_timestamp_utc}`}
            >
              <ul className="space-y-1.5">
                <li className="flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-moss" aria-hidden="true" />
                  <span>
                    Source branch: <code>{payload.manifest.source_branch}</code> (
                    <code>{payload.manifest.source_commit.slice(0, 7)}</code>)
                  </span>
                </li>
                <li>
                  Ground-truth access: <code>reference_occupancy_accessed = {String(payload.manifest.reference_occupancy_accessed)}</code> ·{" "}
                  <code>blind_labels_accessed = {String(payload.manifest.blind_labels_accessed)}</code>
                </li>
                <li>
                  GPS coordinates supplied: <code>{String(payload.manifest.has_gps_coordinates)}</code> (mode: <code>{payload.manifest.map_mode}</code>)
                </li>
                <li>
                  Verified disjoint partitions: <code>{payload.manifest.partitions.cal_sites} CAL</code> /{" "}
                  <code>{payload.manifest.partitions.blind_sites} BLIND</code>
                </li>
              </ul>
            </DisclosurePanel>
          ) : null}

        </div>
      </section>
    </div>
  );
}
