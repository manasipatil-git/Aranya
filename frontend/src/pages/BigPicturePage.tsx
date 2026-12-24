import { motion } from "framer-motion";
import { AlertCircle, ArrowRight, CheckCircle2, Info, TrendingUp } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  CartesianGrid,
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
import { StatusBadge } from "../components/ui/StatusBadge";
import { WarningBanner } from "../components/ui/WarningBanner";
import { loadSummary, loadTrends } from "../data/loader";
import {
  buildRegionalTrendSeries,
  formatPercent,
  formatRegionLabel,
  REGIONS,
  type RegionFilter,
} from "../data/transforms";
import { REGION_COLORS } from "../theme/tokens";
import type { PartitionKey, SummaryData, TrendsData } from "../types/aranya";

export function BigPicturePage() {
  const [partition, setPartition] = useState<PartitionKey>("BLIND_ESTIMATE_ONLY");
  const [regionFilter, setRegionFilter] = useState<RegionFilter>("ALL");
  const [trends, setTrends] = useState<TrendsData | null>(null);
  const [summary, setSummary] = useState<SummaryData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const requestIdRef = useRef(0);

  const fetchAll = (part: PartitionKey) => {
    const reqId = ++requestIdRef.current;
    setLoading(true);
    setError(null);
    Promise.all([loadTrends(part), loadSummary()])
      .then(([tr, sm]) => {
        if (reqId !== requestIdRef.current) return;
        setTrends(tr);
        setSummary(sm);
      })
      .catch((err: unknown) => {
        if (reqId !== requestIdRef.current) return;
        setError(err instanceof Error ? err.message : "Failed to load regional trend data.");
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

  const series = useMemo(
    () => (trends ? buildRegionalTrendSeries(trends.occupancy_trends, partition) : []),
    [trends, partition],
  );

  const visibleRegions = regionFilter === "ALL" ? REGIONS : [regionFilter];
  const isCal = partition === "CAL_OOF";
  const phantom = summary?.phantom_surge_story_cal;

  const regionSummaryCards = useMemo(() => {
    if (!trends) return [];
    return visibleRegions.map((reg) => {
      const w0 = trends.occupancy_trends.find((r) => r.region === reg && r.wave === "W0") ?? null;
      const w3 = trends.occupancy_trends.find((r) => r.region === reg && r.wave === "W3") ?? null;
      const delta =
        w0 && w3 ? (w3.dynamic_fp_p_present - w0.dynamic_fp_p_present) * 100 : null;
      return { region: reg, w0, w3, delta };
    });
  }, [trends, visibleRegions]);

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 sm:py-16 lg:px-8">
      {/* HEADER */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
      >
        <StatusBadge label="Mission 12 · Wildlife Population Investigation" tone="amber" />
        <div className="mt-4 rounded-2xl border border-amber/55 bg-amber-soft px-5 py-3.5 text-xs font-semibold uppercase tracking-[0.08em] text-[#5B4112] sm:text-sm">
          SYNTHETIC DEMONSTRATION DATA — NOT REAL FIELD OBSERVATIONS.
        </div>
        <h1 className="mt-5 font-serif text-4xl font-semibold leading-tight text-forest sm:text-5xl">
          Has wildlife disappeared, or have we stopped detecting it properly?
        </h1>
        <p className="mt-4 max-w-3xl text-lg leading-relaxed text-ink-muted">
          Monitoring records tell us what was detected — not always what remains in nature. Compare
          apparent reports, habitat/monitoring shifts, and ARANYA&apos;s adjusted estimates below.
        </p>
      </motion.div>

      {/* CONTROLS */}
      <div className="mt-10 flex flex-col gap-4 rounded-2xl border border-sage-border bg-white p-5 shadow-card lg:flex-row lg:items-center lg:justify-between">
        <PartitionToggle value={partition} onChange={setPartition} />

        <div
          role="group"
          aria-label="Region filter"
          className="flex flex-wrap items-center gap-2"
        >
          {(["ALL", "CENTRAL", "NORTH", "SOUTH"] as const).map((reg) => (
            <button
              key={reg}
              type="button"
              aria-pressed={regionFilter === reg}
              onClick={() => setRegionFilter(reg)}
              className={`rounded-full border px-4 py-1.5 text-xs font-semibold transition-colors sm:text-sm ${
                regionFilter === reg
                  ? "border-moss bg-moss text-white"
                  : "border-sage-border bg-ivory text-forest hover:bg-sage"
              }`}
            >
              {reg === "ALL" ? "All Regions" : formatRegionLabel(reg)}
            </button>
          ))}
        </div>
      </div>

      {/* PARTITION CLARITY NOTE */}
      <div className="mt-5">
        {isCal ? (
          <WarningBanner tone="amber" title="CAL — Validation partition (60 sites)">
            Showing out-of-fold <strong>ARANYA occupancy estimates</strong> (solid lines) alongside{" "}
            <strong>reference occupancy</strong> (dotted lines) from the validation dataset only.
          </WarningBanner>
        ) : (
          <WarningBanner tone="amber" title="BLIND — Independent estimation (60 sites)">
            Showing <strong>ARANYA model estimates only</strong>. Reference occupancy is withheld
            and is never displayed or inferred for blind sites.
          </WarningBanner>
        )}
      </div>

      {/* MAIN INTERACTIVE CHART */}
      <section className="mt-8 rounded-3xl border border-sage-border bg-white p-6 shadow-card sm:p-8">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h2 className="font-serif text-2xl font-semibold text-forest sm:text-3xl">
              Estimated Presence Across Four Monitoring Waves
            </h2>
            <p className="mt-1 text-sm text-ink-muted">
              {isCal
                ? "Solid lines show ARANYA's estimate; dotted lines show reference occupancy on CAL validation sites."
                : "Solid lines show ARANYA's independent estimate of the probability a species is present."}
            </p>
          </div>
          <StatusBadge
            label={isCal ? "CAL_OOF" : "BLIND_ESTIMATE_ONLY"}
            tone={isCal ? "forest" : "sage"}
          />
        </div>

        <div className="mt-8">
          {loading ? (
            <LoadingState message="Loading regional occupancy trends…" />
          ) : error ? (
            <ErrorState message={error} onRetry={() => fetchAll(partition)} />
          ) : series.length === 0 ? (
            <p className="rounded-xl bg-sage/60 p-8 text-center text-sm text-ink-muted">
              No trend records are available for this selection.
            </p>
          ) : (
            <div className="h-[340px] w-full sm:h-[400px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={series} margin={{ top: 12, right: 20, left: 4, bottom: 8 }}>
                  <CartesianGrid stroke="#E6ECE2" strokeDasharray="3 3" />
                  <XAxis dataKey="wave" tick={{ fill: "#4C5E54", fontSize: 13 }} />
                  <YAxis
                    domain={[0.3, 0.7]}
                    tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                    tick={{ fill: "#4C5E54", fontSize: 12 }}
                    width={48}
                  />
                  <Tooltip
                    formatter={(val: unknown, name: string) =>
                      typeof val === "number" ? [formatPercent(val, 1), name] : ["—", name]
                    }
                    contentStyle={{
                      borderRadius: "12px",
                      borderColor: "#CFD9CB",
                      backgroundColor: "#FFFFFF",
                      fontSize: "13px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "12px" }} />
                  {visibleRegions.map((reg) => (
                    <Line
                      key={`${reg}_hmm`}
                      type="monotone"
                      dataKey={`${reg}_hmm`}
                      name={`${formatRegionLabel(reg)} — ARANYA`}
                      stroke={REGION_COLORS[reg]}
                      strokeWidth={3}
                      dot={{ r: 5 }}
                      activeDot={{ r: 7 }}
                      connectNulls={false}
                    />
                  ))}
                  {isCal
                    ? visibleRegions.map((reg) => (
                        <Line
                          key={`${reg}_true`}
                          type="monotone"
                          dataKey={`${reg}_true`}
                          name={`${formatRegionLabel(reg)} — Reference`}
                          stroke={REGION_COLORS[reg]}
                          strokeWidth={1.8}
                          strokeDasharray="5 5"
                          dot={{ r: 4, fill: "#FFFFFF", strokeWidth: 2 }}
                          connectNulls={false}
                        />
                      ))
                    : null}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <p className="mt-6 rounded-xl bg-ivory px-4 py-3 text-sm leading-relaxed text-ink-muted">
          <strong className="text-forest">Plain-language takeaway:</strong> Across the four
          monitoring waves, estimated presence declines modestly in Central and North rather than
          swinging wildly. Checking monitoring error prevents mistaking equipment shifts for
          dramatic wildlife booms or collapses.
        </p>

        {/* REGIONAL SUMMARY CARDS */}
        {!loading && !error && regionSummaryCards.length > 0 ? (
          <div className="mt-6 grid gap-4 md:grid-cols-3">
            {regionSummaryCards.map(({ region, w0, w3, delta }) => (
              <div
                key={region}
                className="rounded-2xl border border-sage-border bg-ivory/70 p-5"
              >
                <div className="flex items-center justify-between">
                  <p className="text-xs font-bold uppercase tracking-[0.14em] text-forest">
                    {formatRegionLabel(region)}
                  </p>
                  <span
                    className="h-3 w-3 rounded-full"
                    style={{ backgroundColor: REGION_COLORS[region] }}
                    aria-hidden="true"
                  />
                </div>
                <p className="tabular-nums mt-3 font-serif text-2xl font-semibold text-forest">
                  {formatPercent(w0?.dynamic_fp_p_present)} → {formatPercent(w3?.dynamic_fp_p_present)}
                </p>
                <p className="mt-1 text-xs text-ink-muted">
                  W0 to W3 estimate ·{" "}
                  {delta !== null ? `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} percentage points` : "—"}
                </p>
                {isCal && w0 && w3 ? (
                  <p className="mt-2 text-xs text-moss">
                    Reference: {formatPercent(w0.true_occupancy_rate)} →{" "}
                    {formatPercent(w3.true_occupancy_rate)}
                  </p>
                ) : null}
              </div>
            ))}
          </div>
        ) : null}
      </section>

      {/* FEATURED DISCOVERY — THE PHANTOM SURGE */}
      {phantom ? (
        <section className="mt-14 overflow-hidden rounded-3xl border border-forest/15 bg-forest p-6 text-ivory shadow-card sm:p-10">
          <div className="flex flex-wrap items-center gap-3">
            <StatusBadge label="Featured Discovery · CAL Validation Example" tone="amber" />
          </div>
          <h2 className="mt-4 font-serif text-3xl font-semibold text-white sm:text-4xl">
            THE PHANTOM SURGE
          </h2>
          <p className="mt-3 max-w-3xl text-base leading-relaxed text-sage/90 sm:text-lg">
            In the <strong>South region</strong> validation set, ordinary detection logs appeared
            to show a dramatic wildlife recovery — while ecological presence remained flat to
            slightly lower.
          </p>

          <div className="mt-8 grid gap-5 md:grid-cols-3">
            <div className="rounded-2xl border border-white/15 bg-white/10 p-6">
              <div className="flex items-center gap-2 text-amber">
                <TrendingUp className="h-4 w-4" aria-hidden="true" />
                <span className="text-xs font-semibold uppercase tracking-[0.14em]">
                  Naive Detector Reports
                </span>
              </div>
              <p className="tabular-nums mt-3 font-serif text-4xl font-semibold text-white">
                {formatPercent(phantom.any_report_w0, 0)} → {formatPercent(phantom.any_report_w3, 0)}
              </p>
              <p className="mt-2 text-sm text-sage/85">
                Looked like a +
                {((phantom.any_report_w3 - phantom.any_report_w0) * 100).toFixed(0)} percentage-point
                boom.
              </p>
            </div>

            <div className="rounded-2xl border border-white/15 bg-white/10 p-6">
              <div className="flex items-center gap-2 text-sage">
                <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                <span className="text-xs font-semibold uppercase tracking-[0.14em]">
                  ARANYA Estimate
                </span>
              </div>
              <p className="tabular-nums mt-3 font-serif text-4xl font-semibold text-white">
                {formatPercent(phantom.hmm_w0, 1)} → {formatPercent(phantom.hmm_w3, 1)}
              </p>
              <p className="mt-2 text-sm text-sage/85">
                Accounts for missed detections and false alarms.
              </p>
            </div>

            <div className="rounded-2xl border border-white/15 bg-white/10 p-6">
              <div className="flex items-center gap-2 text-sage">
                <AlertCircle className="h-4 w-4" aria-hidden="true" />
                <span className="text-xs font-semibold uppercase tracking-[0.14em]">
                  CAL Reference Occupancy
                </span>
              </div>
              <p className="tabular-nums mt-3 font-serif text-4xl font-semibold text-white">
                {formatPercent(phantom.true_occ_w0, 1)} → {formatPercent(phantom.true_occ_w3, 1)}
              </p>
              <p className="mt-2 text-sm text-sage/85">
                Validation truth remained steady — no surge occurred.
              </p>
            </div>
          </div>

          <p className="mt-7 max-w-3xl text-sm leading-relaxed text-sage/90">
            <strong className="text-amber">Interpretation:</strong> More reports did not
            necessarily mean more species. Changes in detection conditions can create misleading
            trends. This example illustrates statistical adjustment on the CAL validation set — it
            does not claim causal proof about a specific equipment change.
          </p>
        </section>
      ) : null}

      {/* WHAT IS OCCUPANCY? + SCIENTIFIC DETAILS */}
      <div className="mt-12 grid gap-6 lg:grid-cols-12">
        <div className="rounded-2xl border border-sage-border bg-sage/60 p-6 lg:col-span-5">
          <div className="flex items-center gap-2 text-forest">
            <Info className="h-5 w-5" aria-hidden="true" />
            <h3 className="font-serif text-xl font-semibold">What is occupancy?</h3>
          </div>
          <p className="mt-3 text-sm leading-relaxed text-ink-muted">
            Occupancy estimates the <strong>probability that a species is present at a site</strong>{" "}
            during a survey wave — <strong>not the number of individual animals</strong>. A site
            can have high occupancy with only a few individuals, or low occupancy if habitat is
            patchy.
          </p>
        </div>

        <div className="lg:col-span-7">
          <DisclosurePanel
            title="Scientific details"
            subtitle="Nested 5-fold validation, partition separation, and model boundaries"
          >
            <ul className="space-y-2">
              <li>
                <strong>Partitions:</strong> <code>CAL_OOF</code> (60 validation sites) and{" "}
                <code>BLIND_ESTIMATE_ONLY</code> (60 held-out sites) are loaded from separate JSON
                files and never merged.
              </li>
              {summary ? (
                <li>
                  <strong>Validation performance (CAL OOF):</strong> Brier score{" "}
                  <code>{summary.model_validation_cal_oof.brier_score.toFixed(4)}</code> (95% CI{" "}
                  <code>
                    [{summary.model_validation_cal_oof.brier_ci95[0].toFixed(4)},{" "}
                    {summary.model_validation_cal_oof.brier_ci95[1].toFixed(4)}]
                  </code>
                  ), ROC-AUC <code>{summary.model_validation_cal_oof.roc_auc.toFixed(4)}</code>,
                  ECE <code>{summary.model_validation_cal_oof.ece_5bin.toFixed(4)}</code>.
                </li>
              ) : null}
              <li>
                <strong>Null safety:</strong> Missing reference or baseline fields on{" "}
                <code>BLIND</code> remain <code>null</code> and are never converted to zero.
              </li>
            </ul>
          </DisclosurePanel>
        </div>
      </div>

      <div className="mt-10">
        <LinkButton to="/missing" variant="primary">
          Next: What Are We Missing?
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </LinkButton>
      </div>
    </div>
  );
}
