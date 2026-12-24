import { motion } from "framer-motion";
import { ArrowRight, Mic, Camera, ShieldCheck, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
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
import { loadLedger, loadSpecies } from "../data/loader";
import {
  difficultyLabel,
  enrichSpeciesList,
  filterLedgerForSpecies,
  filterSpecies,
  formatGuildLabel,
  formatNumber,
  formatPercent,
  formatRegionLabel,
  type DifficultyFilter,
} from "../data/transforms";
import type {
  EcologicalStatus,
  GhostLedgerData,
  PartitionKey,
  SpeciesData,
} from "../types/aranya";

const STATUS_DISPLAY: Record<EcologicalStatus, string> = {
  likely_persisting: "Likely persisting",
  likely_local_loss: "Likely local loss",
  ghost_report_suspect: "Ghost-report suspect",
  silent_survivor_suspect: "Silent-survivor suspect",
  unresolved: "Unresolved",
};

export function BiodiversityPage() {
  const [partition, setPartition] = useState<PartitionKey>("BLIND_ESTIMATE_ONLY");
  const [guildFilter, setGuildFilter] = useState<string>("ALL");
  const [difficultyFilter, setDifficultyFilter] = useState<DifficultyFilter>("ALL");
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const [speciesData, setSpeciesData] = useState<SpeciesData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Lazy-loaded ledger cache per partition (never fetched at initial page load!)
  const [ledgerData, setLedgerData] = useState<GhostLedgerData | null>(null);
  const [ledgerLoading, setLedgerLoading] = useState(false);
  const [ledgerError, setLedgerError] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<"ALL" | EcologicalStatus>("ALL");
  const speciesReqRef = useRef(0);
  const ledgerReqRef = useRef(0);

  const fetchSpecies = (part: PartitionKey) => {
    const reqId = ++speciesReqRef.current;
    ledgerReqRef.current += 1; // invalidate any in-flight ledger fetch from the previous partition
    setLoading(true);
    setError(null);
    setLedgerData(null);
    setLedgerLoading(false);
    setLedgerError(null);
    setSelectedId(null);
    loadSpecies(part)
      .then((res) => {
        if (reqId !== speciesReqRef.current) return;
        setSpeciesData(res);
      })
      .catch((err: unknown) => {
        if (reqId !== speciesReqRef.current) return;
        setError(err instanceof Error ? err.message : "Failed to load species metadata.");
      })
      .finally(() => {
        if (reqId !== speciesReqRef.current) return;
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchSpecies(partition);
    return () => {
      speciesReqRef.current += 1;
      ledgerReqRef.current += 1;
    };
  }, [partition]);

  const handleSelectSpecies = (speciesId: string) => {
    setSelectedId(speciesId);
    setStatusFilter("ALL");
    if (!ledgerData || ledgerData.partition !== (partition === "CAL_OOF" ? "CAL" : "BLIND")) {
      const reqId = ++ledgerReqRef.current;
      setLedgerLoading(true);
      setLedgerError(null);
      loadLedger(partition)
        .then((res) => {
          if (reqId !== ledgerReqRef.current) return;
          setLedgerData(res);
        })
        .catch((err: unknown) => {
          if (reqId !== ledgerReqRef.current) return;
          setLedgerError(
            err instanceof Error ? err.message : "Failed to load Ghost Ledger records.",
          );
        })
        .finally(() => {
          if (reqId !== ledgerReqRef.current) return;
          setLedgerLoading(false);
        });
    }
  };

  const enriched = useMemo(
    () => (speciesData ? enrichSpeciesList(speciesData) : []),
    [speciesData],
  );

  const guilds = useMemo(
    () => Array.from(new Set(enriched.map((e) => e.meta.guild))).sort(),
    [enriched],
  );

  const filtered = useMemo(
    () => filterSpecies(enriched, guildFilter, difficultyFilter),
    [enriched, guildFilter, difficultyFilter],
  );

  const selected = useMemo(
    () => enriched.find((e) => e.meta.species_id === selectedId) ?? null,
    [enriched, selectedId],
  );

  const selectedWaveSeries = useMemo(() => {
    if (!speciesData || !selectedId) return [];
    return speciesData.mean_occupancy_by_species_wave
      .filter((r) => r.species_id === selectedId)
      .sort((a, b) => a.wave.localeCompare(b.wave));
  }, [speciesData, selectedId]);

  const selectedStatusSeries = useMemo(() => {
    if (!speciesData || !selectedId) return [];
    return speciesData.status_counts_by_species
      .filter((r) => r.species_id === selectedId)
      .map((r) => ({ ...r, label: STATUS_DISPLAY[r.ecological_status] }))
      .sort((a, b) => b.count - a.count);
  }, [speciesData, selectedId]);

  const selectedDisapp = useMemo(() => {
    if (!speciesData || !selectedId) return [];
    return speciesData.local_disappearance.filter((r) => r.species_id === selectedId);
  }, [speciesData, selectedId]);

  const selectedLedgerRows = useMemo(() => {
    if (!ledgerData || !selectedId) return [];
    return filterLedgerForSpecies(ledgerData.records, selectedId, statusFilter);
  }, [ledgerData, selectedId, statusFilter]);

  const isCal = partition === "CAL_OOF";

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 sm:py-16 lg:px-8">
      {/* HEADER */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
      >
        <StatusBadge label="Section D · Species-Level Discovery" tone="sage" />
        <h1 className="mt-5 font-serif text-4xl font-semibold leading-tight text-forest sm:text-5xl">
          THE SPECIES THAT MONITORING MAY BE MISSING.
        </h1>
        <p className="mt-4 max-w-3xl text-lg leading-relaxed text-ink-muted">
          Different species face different detection challenges. ARANYA helps identify where
          monitoring uncertainty deserves attention.
        </p>
      </motion.div>

      {/* CONTROLS */}
      <div className="mt-10 space-y-4 rounded-2xl border border-sage-border bg-white p-5 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <PartitionToggle value={partition} onChange={setPartition} />
          <p className="text-xs text-ink-muted">
            Species records use supplied IDs &amp; guilds only (no invented names).
          </p>
        </div>

        <div className="grid gap-4 border-t border-sage-border/70 pt-4 sm:grid-cols-3">
          <label className="block">
            <span className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
              Ecological guild
            </span>
            <select
              value={guildFilter}
              onChange={(e) => setGuildFilter(e.target.value)}
              className="mt-1.5 w-full rounded-xl border border-sage-border bg-ivory px-3 py-2 text-sm text-forest focus:border-moss"
            >
              <option value="ALL">All guilds</option>
              {guilds.map((g) => (
                <option key={g} value={g}>
                  {formatGuildLabel(g)}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
              Detection difficulty (SSI)
            </span>
            <select
              value={difficultyFilter}
              onChange={(e) => setDifficultyFilter(e.target.value as DifficultyFilter)}
              className="mt-1.5 w-full rounded-xl border border-sage-border bg-ivory px-3 py-2 text-sm text-forest focus:border-moss"
            >
              <option value="ALL">All difficulty levels</option>
              <option value="HIGH">High challenge (SSI ≥ 0.55)</option>
              <option value="MODERATE">Moderate (0.40–0.55)</option>
              <option value="LOWER">Lower (&lt; 0.40)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
              Quick-select species
            </span>
            <select
              value={selectedId ?? ""}
              onChange={(e) => {
                if (e.target.value) handleSelectSpecies(e.target.value);
                else setSelectedId(null);
              }}
              className="mt-1.5 w-full rounded-xl border border-sage-border bg-ivory px-3 py-2 text-sm text-forest focus:border-moss"
            >
              <option value="">Choose a species to inspect…</option>
              {enriched.map((item) => (
                <option key={item.meta.species_id} value={item.meta.species_id}>
                  {item.meta.species_id} — {formatGuildLabel(item.meta.guild)}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {/* SCIENTIFIC DISCLOSURES */}
      <div className="mt-6 space-y-3">
        <WarningBanner tone="amber" title="Model-based classifications">
          Ghost Ledger classifications are model-based assessments, not confirmed ecological
          outcomes. Ghost suspect classifications can include sites where the species is genuinely
          present.
          {isCal ? (
            <span className="mt-1 block">
              <strong>CAL validation caveat only:</strong> The independent scientific audit found
              approximately <strong>9.5% actual presence</strong> among{" "}
              <code>ghost_report_suspect</code> CAL classifications. Do not treat this figure as a
              known BLIND error rate.
            </span>
          ) : null}
        </WarningBanner>
      </div>

      {/* SPECIES GRID */}
      <section className="mt-10">
        {loading ? (
          <LoadingState message="Loading species discovery cards…" />
        ) : error ? (
          <ErrorState message={error} onRetry={() => fetchSpecies(partition)} />
        ) : filtered.length === 0 ? (
          <div className="rounded-2xl border border-sage-border bg-white p-10 text-center text-sm text-ink-muted shadow-card">
            No species match the selected guild and difficulty filters.
          </div>
        ) : (
          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {filtered.map((item) => {
              const active = selectedId === item.meta.species_id;
              return (
                <button
                  key={item.meta.species_id}
                  type="button"
                  onClick={() => handleSelectSpecies(item.meta.species_id)}
                  className={`flex flex-col rounded-2xl border p-6 text-left shadow-card transition-all duration-200 hover:shadow-card-hover ${
                    active
                      ? "border-forest bg-sage/50 ring-2 ring-forest/30"
                      : "border-sage-border bg-white hover:border-moss"
                  }`}
                >
                  <div className="flex w-full items-start justify-between gap-2">
                    <div>
                      <p className="font-serif text-2xl font-semibold text-forest">
                        {item.meta.species_id}
                      </p>
                      <p className="mt-0.5 text-xs font-semibold uppercase tracking-[0.12em] text-moss">
                        {formatGuildLabel(item.meta.guild)}
                      </p>
                    </div>
                    <StatusBadge
                      label={difficultyLabel(item.tier)}
                      tone={item.tier === "HIGH" ? "rust" : item.tier === "MODERATE" ? "amber" : "sage"}
                    />
                  </div>

                  <p className="mt-4 text-sm leading-relaxed text-ink-muted">
                    {item.challengeNote}
                  </p>

                  <div className="mt-5 grid w-full grid-cols-3 gap-2 border-t border-sage-border/70 pt-4 text-xs">
                    <div>
                      <span className="flex items-center gap-1 text-ink-muted">
                        <Mic className="h-3 w-3" aria-hidden="true" /> Audio
                      </span>
                      <p className="tabular-nums mt-0.5 font-semibold text-forest">
                        {formatNumber(item.meta.audio_suitability, 2)}
                      </p>
                    </div>
                    <div>
                      <span className="flex items-center gap-1 text-ink-muted">
                        <Camera className="h-3 w-3" aria-hidden="true" /> Camera
                      </span>
                      <p className="tabular-nums mt-0.5 font-semibold text-forest">
                        {formatNumber(item.meta.camera_suitability, 2)}
                      </p>
                    </div>
                    <div>
                      <span className="text-ink-muted">Mean SSI</span>
                      <p className="tabular-nums mt-0.5 font-semibold text-forest">
                        {formatNumber(item.ssi?.mean_ssi ?? null, 3)}
                      </p>
                    </div>
                  </div>

                  <div className="mt-3 flex w-full items-center justify-between text-xs text-ink-muted">
                    <span>Conservation weight (supplied): {item.meta.conservation_weight}/4</span>
                    <span className="font-semibold text-forest">Inspect →</span>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* INTERACTIVE SPECIES DETAIL PANEL (LAZY LEDGER LOAD) */}
      {selected ? (
        <section
          aria-label={`Detailed view for ${selected.meta.species_id}`}
          className="mt-12 rounded-3xl border border-forest/20 bg-white p-6 shadow-card-hover sm:p-8"
        >
          <div className="flex items-start justify-between gap-4 border-b border-sage-border pb-5">
            <div>
              <StatusBadge
                label={`${isCal ? "CAL_OOF" : "BLIND_ESTIMATE_ONLY"} · Lazy-loaded Detail`}
                tone="forest"
              />
              <h2 className="mt-3 font-serif text-3xl font-semibold text-forest">
                {selected.meta.species_id} — {formatGuildLabel(selected.meta.guild)}
              </h2>
              <p className="mt-1 text-sm text-ink-muted">{selected.challengeNote}</p>
            </div>
            <button
              type="button"
              aria-label="Close species detail"
              onClick={() => setSelectedId(null)}
              className="flex h-10 w-10 items-center justify-center rounded-full border border-sage-border text-forest hover:bg-sage"
            >
              <X className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>

          <div className="mt-8 grid gap-8 lg:grid-cols-2">
            <div>
              <h3 className="font-serif text-xl font-semibold text-forest">
                Occupancy Estimate Across Four Waves
              </h3>
              <p className="mt-1 text-xs text-ink-muted">
                Average estimated probability of presence across {isCal ? "CAL" : "BLIND"} sites.
              </p>
              <div className="mt-4 h-[250px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={selectedWaveSeries}>
                    <CartesianGrid stroke="#E6ECE2" strokeDasharray="3 3" />
                    <XAxis dataKey="wave" tick={{ fill: "#4C5E54", fontSize: 12 }} />
                    <YAxis
                      domain={[0, 1]}
                      tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                      tick={{ fill: "#4C5E54", fontSize: 12 }}
                      width={44}
                    />
                    <Tooltip
                      formatter={(val: unknown) =>
                        typeof val === "number" ? [formatPercent(val, 1), "Mean presence"] : ["—", "Mean presence"]
                      }
                    />
                    <Line
                      type="monotone"
                      dataKey="p_present"
                      stroke="#173D31"
                      strokeWidth={3}
                      dot={{ r: 5 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div>
              <h3 className="font-serif text-xl font-semibold text-forest">
                Ghost Ledger Status Distribution
              </h3>
              <p className="mt-1 text-xs text-ink-muted">
                Model-based classifications across all site-wave records for {selected.meta.species_id}.
              </p>
              <div className="mt-4 h-[250px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={selectedStatusSeries} layout="vertical" margin={{ left: 24, right: 20 }}>
                    <CartesianGrid stroke="#E6ECE2" strokeDasharray="3 3" />
                    <XAxis type="number" tick={{ fill: "#4C5E54", fontSize: 12 }} />
                    <YAxis
                      type="category"
                      dataKey="label"
                      width={135}
                      tick={{ fill: "#18241E", fontSize: 11 }}
                    />
                    <Tooltip />
                    <Bar dataKey="count" fill="#315C46" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* REGIONAL PERSISTENCE SUMMARY */}
          {selectedDisapp.length > 0 ? (
            <div className="mt-8 grid gap-4 md:grid-cols-3">
              {selectedDisapp.map((row) => (
                <div
                  key={row.region}
                  className="rounded-2xl border border-sage-border bg-ivory/75 p-4 text-sm"
                >
                  <p className="text-xs font-bold uppercase tracking-[0.12em] text-forest">
                    {formatRegionLabel(row.region)}
                  </p>
                  <div className="mt-2 space-y-1 text-xs text-ink-muted">
                    <p>
                      Persistence: <strong className="text-forest">{formatPercent(row.mean_p_persist)}</strong>
                    </p>
                    <p>
                      Colonisation: <strong className="text-forest">{formatPercent(row.mean_p_colonise)}</strong>
                    </p>
                    <p>
                      Local extinction (per wave):{" "}
                      <strong className="text-forest">{formatPercent(row.mean_p_local_extinction)}</strong>
                    </p>
                  </div>
                </div>
              ))}
            </div>
          ) : null}

          {/* LAZY-LOADED GHOST LEDGER EXPLANATIONS */}
          <div className="mt-8 border-t border-sage-border pt-6">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h3 className="font-serif text-xl font-semibold text-forest">
                  Site-level Ghost Ledger explanations
                </h3>
                <p className="text-xs text-ink-muted">
                  Loaded on demand from <code>{isCal ? "cal" : "blind"}/ledger.json</code> and
                  cached locally in memory.
                </p>
              </div>
              <select
                aria-label="Filter ledger by ecological status"
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value as "ALL" | EcologicalStatus)}
                className="rounded-xl border border-sage-border bg-ivory px-3 py-2 text-xs font-semibold text-forest"
              >
                <option value="ALL">All statuses</option>
                {(Object.keys(STATUS_DISPLAY) as EcologicalStatus[]).map((st) => (
                  <option key={st} value={st}>
                    {STATUS_DISPLAY[st]}
                  </option>
                ))}
              </select>
            </div>

            <div className="mt-4">
              {ledgerLoading ? (
                <LoadingState message={`Loading ${isCal ? "CAL" : "BLIND"} Ghost Ledger records on demand…`} />
              ) : ledgerError ? (
                <ErrorState message={ledgerError} />
              ) : selectedLedgerRows.length === 0 ? (
                <p className="rounded-xl bg-sage/50 p-6 text-center text-sm text-ink-muted">
                  No Ghost Ledger entries match this status filter.
                </p>
              ) : (
                <div className="grid gap-3 md:grid-cols-2">
                  {selectedLedgerRows.slice(0, 6).map((rec) => (
                    <article
                      key={`${rec.site_id}-${rec.wave}`}
                      className="rounded-2xl border border-sage-border bg-ivory/60 p-4 text-sm"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="font-semibold text-forest">
                          {rec.site_id} · {formatRegionLabel(rec.region)} · {rec.wave}
                        </p>
                        <StatusBadge
                          label={STATUS_DISPLAY[rec.ecological_status]}
                          tone={
                            rec.ecological_status === "ghost_report_suspect"
                              ? "amber"
                              : rec.ecological_status === "likely_persisting"
                                ? "forest"
                                : "sage"
                          }
                        />
                      </div>
                      <p className="mt-2 text-xs leading-relaxed text-ink-muted">
                        {rec.explanation}
                      </p>
                      <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-ink-muted">
                        <span>Presence: {formatPercent(rec.p_present)}</span>
                        <span>
                          Param SD: {formatNumber(rec.parameter_uncertainty, 3)}
                        </span>
                        <span>Miss risk: {formatPercent(rec.estimated_miss_risk)}</span>
                        <span>FP risk: {formatPercent(rec.estimated_false_report_risk)}</span>
                      </p>
                    </article>
                  ))}
                </div>
              )}
              {selectedLedgerRows.length > 6 ? (
                <p className="mt-3 text-xs text-ink-muted">
                  Showing first 6 of {selectedLedgerRows.length} matching records for readability.
                </p>
              ) : null}
            </div>
          </div>
        </section>
      ) : null}

      {/* SCIENTIFIC DETAILS */}
      <div className="mt-10">
        <DisclosurePanel
          title="Scientific details"
          subtitle="Uncertainty disclosures, bootstrap asymmetry, and metric definitions"
        >
          <ul className="space-y-2">
            <li className="flex items-start gap-2">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-moss" aria-hidden="true" />
              <span>
                <strong>Bootstrap asymmetry:</strong> <code>CAL</code> intervals average{" "}
                <code>~74</code> out-of-bag draws (<code>53–93</code> of <code>B=200</code>);{" "}
                <code>BLIND</code> uses all <code>200</code> draws.
              </span>
            </li>
            <li>
              <strong><code>monitoring_information</code>:</strong> A realised log-likelihood
              evidence contrast (NOT expected information gain or KL divergence). False positives can
              inflate it; use Stage 6 exact SSI/MIG for monitoring-design informativeness.
            </li>
            <li>
              <strong>Collinearity:</strong> State uncertainty, parameter uncertainty, and
              two-specification model sensitivity are strongly correlated (<code>CAL</code> Spearman{" "}
              <code>ρ = 0.86–0.98</code>).
            </li>
            <li>
              <strong>Thresholds:</strong> Status thresholds (<code>0.35 / 0.65</code>) are
              calibrated on <code>CAL_OOF</code> predictions (not doubly nested).
            </li>
          </ul>
        </DisclosurePanel>
      </div>

      <div className="mt-10">
        <LinkButton to="/investigate" variant="primary">
          Next: Where Should We Investigate?
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </LinkButton>
      </div>
    </div>
  );
}
