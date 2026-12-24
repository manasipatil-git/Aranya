import { motion } from "framer-motion";
import { ArrowRight, EyeOff } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { LinkButton } from "../components/ui/Button";
import { DisclosurePanel } from "../components/ui/DisclosurePanel";
import { ErrorState } from "../components/ui/ErrorState";
import { LoadingState } from "../components/ui/LoadingState";
import { PartitionToggle } from "../components/ui/PartitionToggle";
import { SectionHeading } from "../components/ui/SectionHeading";
import { StatusBadge } from "../components/ui/StatusBadge";
import { WarningBanner } from "../components/ui/WarningBanner";
import { loadSsi, loadTrends } from "../data/loader";
import {
  buildSensitivitySeries,
  buildSsiWaveSeries,
  formatNumber,
  formatPercent,
  formatRegionLabel,
  REGIONS,
} from "../data/transforms";
import { REGION_COLORS } from "../theme/tokens";
import type { PartitionKey, RegionCode, SsiData, TrendsData } from "../types/aranya";

export function MissingPage() {
  const [partition, setPartition] = useState<PartitionKey>("BLIND_ESTIMATE_ONLY");
  const [selectedRegion, setSelectedRegion] = useState<RegionCode>("NORTH");
  const [ssi, setSsi] = useState<SsiData | null>(null);
  const [trends, setTrends] = useState<TrendsData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const requestIdRef = useRef(0);

  const fetchAll = (part: PartitionKey) => {
    const reqId = ++requestIdRef.current;
    setLoading(true);
    setError(null);
    Promise.all([loadSsi(part), loadTrends(part)])
      .then(([sData, tData]) => {
        if (reqId !== requestIdRef.current) return;
        setSsi(sData);
        setTrends(tData);
      })
      .catch((err: unknown) => {
        if (reqId !== requestIdRef.current) return;
        setError(err instanceof Error ? err.message : "Failed to load monitoring blind-spot data.");
      })
      .finally(() => {
        if (reqId !== requestIdRef.current) return;
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchAll(partition);
    return () => {
      requestIdRef.current += 1;
    };
  }, [partition]);

  const ssiWaveSeries = useMemo(() => (ssi ? buildSsiWaveSeries(ssi.by_region_wave) : []), [ssi]);

  const northHighlight = useMemo(() => {
    if (!ssi) return null;
    const w0 = ssi.by_region_wave.find((r) => r.region === "NORTH" && r.wave === "W0") ?? null;
    const w3 = ssi.by_region_wave.find((r) => r.region === "NORTH" && r.wave === "W3") ?? null;
    return { w0, w3 };
  }, [ssi]);

  const selectedRegionRows = useMemo(
    () =>
      ssi
        ? ssi.by_region_wave
            .filter((r) => r.region === selectedRegion)
            .sort((a, b) => a.wave.localeCompare(b.wave))
        : [],
    [ssi, selectedRegion],
  );

  const sensitivitySeries = useMemo(
    () => (trends ? buildSensitivitySeries(trends.monitoring_sensitivity, selectedRegion) : []),
    [trends, selectedRegion],
  );

  const extrapolatedWaves = useMemo(
    () => sensitivitySeries.filter((p) => p.scenBExtrapolated).map((p) => p.wave),
    [sensitivitySeries],
  );

  const yDomain: [number, number] = trends?.sensitivity_y_range ?? [0, 0.65];

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 sm:py-16 lg:px-8">
      {/* HEADER */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
      >
        <StatusBadge label="Section C · Blind Spots & Monitoring Sensitivity" tone="sage" />
        <h1 className="mt-5 font-serif text-4xl font-semibold leading-tight text-forest sm:text-5xl">
          THE SILENCE OF A SENSOR IS NOT PROOF OF ABSENCE.
        </h1>
        <p className="mt-4 max-w-3xl text-lg leading-relaxed text-ink-muted">
          A species may still be present even when monitoring systems fail to detect it.
        </p>
      </motion.div>

      {/* PARTITION TOGGLE */}
      <div className="mt-10 flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-sage-border bg-white p-5 shadow-card">
        <PartitionToggle value={partition} onChange={setPartition} />
        <StatusBadge
          label={partition === "CAL_OOF" ? "CAL_OOF · Exact 2^K" : "BLIND_ESTIMATE_ONLY · Exact 2^K"}
          tone="sage"
        />
      </div>

      {loading ? (
        <div className="mt-8">
          <LoadingState message="Loading Sensor Shadow Index and monitoring scenarios…" />
        </div>
      ) : error ? (
        <div className="mt-8">
          <ErrorState message={error} onRetry={() => fetchAll(partition)} />
        </div>
      ) : ssi && trends ? (
        <>
          {/* PART A — SENSOR SHADOW INDEX */}
          <section className="mt-12">
            <SectionHeading
              eyebrow="Part A · Sensor Shadow Index (SSI)"
              title="Measuring how much our sensors leave us in the dark"
              subtitle="SSI measures how uninformative monitoring conditions are. Scores near zero mean clear, informative monitoring. Scores near one mean sensors provide very little evidence either way."
            />

            <div className="mt-8 grid gap-6 lg:grid-cols-12">
              <div className="rounded-3xl border border-sage-border bg-white p-6 shadow-card lg:col-span-8">
                <h3 className="font-serif text-xl font-semibold text-forest">
                  Monitoring Blind Spots Across Regions (SSI, 0–1 Scale)
                </h3>
                <p className="mt-1 text-sm text-ink-muted">
                  Higher values mean less informative monitoring conditions.
                </p>
                <div className="mt-6 h-[320px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={ssiWaveSeries} margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
                      <CartesianGrid stroke="#E6ECE2" strokeDasharray="3 3" />
                      <XAxis dataKey="wave" tick={{ fill: "#4C5E54", fontSize: 13 }} />
                      <YAxis domain={[0, 1]} tick={{ fill: "#4C5E54", fontSize: 12 }} width={42} />
                      <Tooltip
                        formatter={(val: unknown, name: string) =>
                          typeof val === "number" ? [formatNumber(val, 3), name] : ["—", name]
                        }
                        contentStyle={{ borderRadius: "12px", borderColor: "#CFD9CB" }}
                      />
                      <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "10px" }} />
                      {REGIONS.map((reg) => (
                        <Line
                          key={reg}
                          type="monotone"
                          dataKey={reg}
                          name={formatRegionLabel(reg)}
                          stroke={REGION_COLORS[reg]}
                          strokeWidth={reg === "NORTH" ? 3.5 : 2.4}
                          dot={{ r: reg === "NORTH" ? 5 : 4 }}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="flex flex-col justify-between rounded-3xl border border-forest/15 bg-forest p-7 text-ivory shadow-card lg:col-span-4">
                <div>
                  <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl bg-white/10 text-amber">
                    <EyeOff className="h-5 w-5" aria-hidden="true" />
                  </span>
                  <p className="mt-5 text-xs font-semibold uppercase tracking-[0.16em] text-amber">
                    Spotlight · North Region
                  </p>
                  <h3 className="mt-2 font-serif text-2xl font-semibold text-white">
                    Worsening sensor shadow
                  </h3>
                  <p className="tabular-nums mt-5 font-serif text-4xl font-semibold text-white">
                    {formatNumber(northHighlight?.w0?.mean_ssi, 3)} →{" "}
                    {formatNumber(northHighlight?.w3?.mean_ssi, 3)}
                  </p>
                  <p className="mt-2 text-sm text-sage/85">
                    {partition === "CAL_OOF" ? "CAL validation" : "BLIND estimation"} North mean
                    SSI rose sharply between W0 and W3 — meaning silence there became far less
                    informative about whether species are truly absent.
                  </p>
                </div>
                <div className="mt-6 rounded-xl border border-white/15 bg-white/10 p-3 text-xs text-sage/90">
                  Scale guide: <strong>0.0</strong> = very informative · <strong>1.0</strong> =
                  completely uninformative.
                </div>
              </div>
            </div>
          </section>

          {/* PART B — WHERE MONITORING STRUGGLES */}
          <section className="mt-14 rounded-3xl border border-sage-border bg-white p-6 shadow-card sm:p-8">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.16em] text-moss">
                  Part B · Where Monitoring Struggles
                </p>
                <h2 className="mt-2 font-serif text-2xl font-semibold text-forest sm:text-3xl">
                  Compare one region across all four waves
                </h2>
              </div>
              <div role="group" aria-label="Select region" className="flex flex-wrap gap-2">
                {REGIONS.map((reg) => (
                  <button
                    key={reg}
                    type="button"
                    aria-pressed={selectedRegion === reg}
                    onClick={() => setSelectedRegion(reg)}
                    className={`rounded-full border px-4 py-1.5 text-xs font-semibold transition-colors sm:text-sm ${
                      selectedRegion === reg
                        ? "border-forest bg-forest text-ivory"
                        : "border-sage-border bg-ivory text-forest hover:bg-sage"
                    }`}
                  >
                    {formatRegionLabel(reg)}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-8 h-[300px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={selectedRegionRows} margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
                  <CartesianGrid stroke="#E6ECE2" strokeDasharray="3 3" />
                  <XAxis dataKey="wave" tick={{ fill: "#4C5E54", fontSize: 13 }} />
                  <YAxis domain={[0, 1]} tick={{ fill: "#4C5E54", fontSize: 12 }} width={42} />
                  <Tooltip
                    formatter={(val: unknown, name: string) =>
                      typeof val === "number" ? [formatNumber(val, 3), name] : ["—", name]
                    }
                    contentStyle={{ borderRadius: "12px", borderColor: "#CFD9CB" }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "10px" }} />
                  <Line
                    type="monotone"
                    dataKey="mean_ssi"
                    name="Sensor Shadow Index (SSI)"
                    stroke="#173D31"
                    strokeWidth={3}
                    dot={{ r: 5 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="mean_miss_risk"
                    name="Missed-detection risk"
                    stroke="#315C46"
                    strokeWidth={2}
                    strokeDasharray="4 4"
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="mean_false_report_risk"
                    name="False-report risk"
                    stroke="#D3A34A"
                    strokeWidth={2}
                    dot={{ r: 4 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-4 text-sm text-ink-muted">
              Showing <strong>{formatRegionLabel(selectedRegion)}</strong> on a shared 0–1 scale.
              Missed-detection risk reflects the chance a present species goes unrecorded across a
              wave; false-report risk reflects the chance of at least one false alarm when absent.
            </p>
          </section>

          {/* PART C — MONITORING CONDITIONS (SCENARIOS A–D) */}
          <section className="mt-14 rounded-3xl border border-sage-border bg-white p-6 shadow-card sm:p-8">
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-moss">
              Part C · Monitoring Conditions (Scenarios A–D)
            </p>
            <h2 className="mt-2 font-serif text-2xl font-semibold text-forest sm:text-3xl">
              How sensitive are detection rates to changing conditions?
            </h2>
            <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ink-muted">
              These model-based sensitivity comparisons hold ARANYA&apos;s Stage 4 occupancy
              estimates frozen and adjust only monitoring conditions for{" "}
              <strong>{formatRegionLabel(selectedRegion)}</strong> (consistent 0–0.65 vertical scale).
            </p>

            <div className="mt-5 space-y-3">
              <WarningBanner tone="amber" title="Non-causal sensitivity analysis">
                These scenarios explore monitoring-condition sensitivity. They do not prove that a
                specific equipment change caused the observed pattern.
              </WarningBanner>

              {extrapolatedWaves.length > 0 ? (
                <WarningBanner tone="rust" title="Unsupported firmware comparison excluded">
                  <strong>
                    {formatRegionLabel(selectedRegion)} {extrapolatedWaves.join(" & ")}
                  </strong>{" "}
                  Scenario B lacks contemporaneous F1 overlap (
                  <code>extrapolated_no_f1_overlap_in_wave</code>). These points are excluded from
                  validated regional trend comparisons (<code>N/A (extrapolated)</code>) and must
                  not be treated as verified counterfactual outcomes.
                </WarningBanner>
              ) : null}
            </div>

            <div className="mt-8 h-[340px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  data={sensitivitySeries.map((p) => ({
                    ...p,
                    // Never plot unsupported extrapolated Scenario B points as validated lines
                    scenBSupported: p.scenBExtrapolated ? null : p.scenB,
                  }))}
                  margin={{ top: 10, right: 20, left: 0, bottom: 8 }}
                >
                  <CartesianGrid stroke="#E6ECE2" strokeDasharray="3 3" />
                  <XAxis dataKey="wave" tick={{ fill: "#4C5E54", fontSize: 13 }} />
                  <YAxis
                    domain={yDomain}
                    tickFormatter={(v: number) => formatPercent(v, 0)}
                    tick={{ fill: "#4C5E54", fontSize: 12 }}
                    width={46}
                  />
                  <Tooltip
                    formatter={(val: unknown, name: string) =>
                      typeof val === "number" ? [formatPercent(val, 1), name] : ["N/A (extrapolated)", name]
                    }
                    contentStyle={{ borderRadius: "12px", borderColor: "#CFD9CB" }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "10px" }} />
                  <Bar dataKey="raw" name="Observed raw reports" fill="#CBD6C7" radius={[6, 6, 0, 0]} />
                  <Line
                    type="monotone"
                    dataKey="frozenOcc"
                    name="Frozen Stage 4 occupancy"
                    stroke="#0F2921"
                    strokeWidth={2.4}
                    strokeDasharray="3 3"
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="scenD"
                    name="D: Observed conditions"
                    stroke="#173D31"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="scenA"
                    name="A: W0 baseline conditions"
                    stroke="#3D6E70"
                    strokeWidth={2}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="scenBSupported"
                    name="B: F1 standardised (supported only)"
                    stroke="#A24535"
                    strokeWidth={2}
                    dot={{ r: 4 }}
                    connectNulls={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="scenC"
                    name="C: Valid-visit effort"
                    stroke="#D3A34A"
                    strokeWidth={2}
                    dot={{ r: 4 }}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            <div className="mt-6">
              <DisclosurePanel
                title="Scientific details"
                subtitle="Exact enumeration, frozen occupancy rationale, and Scenario C scope"
              >
                <ul className="space-y-2">
                  <li>
                    <strong>Exact SSI:</strong> Computed via exact <code>2^K</code> binary
                    enumeration under a neutral 50:50 prior (<code>4,800/4,800</code> cells exact;{" "}
                    <code>K ∈ [5, 12]</code>; zero Monte Carlo fallback in production).
                  </li>
                  <li>
                    <strong>Scenario C scope:</strong> Adjusts continuous <code>effort_ratio</code>{" "}
                    on already-valid visits only; it does <em>not</em> restore missing or zero-effort
                    surveys.
                  </li>
                  <li>
                    <strong>Model fit:</strong> <code>CAL</code> observation-model curves use
                    full-CAL fitted Stage 3 models (in-sample for <code>CAL</code>, out-of-sample
                    for <code>BLIND</code>). <code>posterior_recomputed = false</code>.
                  </li>
                </ul>
              </DisclosurePanel>
            </div>
          </section>

          {/* PART D — KEY TAKEAWAY */}
          <section className="mt-14 rounded-3xl border border-sage-border bg-sage px-6 py-12 text-center sm:px-12">
            <p className="text-xs font-semibold uppercase tracking-[0.18em] text-moss">
              Key Takeaway
            </p>
            <h2 className="mx-auto mt-3 max-w-3xl font-serif text-3xl font-semibold leading-tight text-forest sm:text-4xl">
              WE MUST IMPROVE HOW WE OBSERVE NATURE, NOT JUST COUNT WHAT WE DETECT.
            </h2>
            <div className="mt-8">
              <LinkButton to="/biodiversity" variant="primary">
                Next: Hidden Biodiversity
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </LinkButton>
            </div>
          </section>
        </>
      ) : null}
    </div>
  );
}
