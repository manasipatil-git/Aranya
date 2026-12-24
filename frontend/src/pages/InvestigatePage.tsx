import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ErrorState } from "../components/ui/ErrorState";
import { LoadingState } from "../components/ui/LoadingState";
import { PartitionToggle } from "../components/ui/PartitionToggle";
import { loadExpedition } from "../data/loader";
import { REGION_COLORS } from "../theme/tokens";
import type { ExpeditionData, ExpeditionSite, PartitionKey, RegionCode } from "../types/aranya";
import { regionSpend, sortSites, type SortKey } from "./investigate";

const heading = "font-mono text-xs uppercase tracking-[0.12em] text-moss";
const REGIONS: RegionCode[] = ["CENTRAL", "NORTH", "SOUTH"];

export function InvestigatePage() {
  const [partition, setPartition] = useState<PartitionKey>("BLIND_ESTIMATE_ONLY");
  const [data, setData] = useState<ExpeditionData | null>(null);
  const [error, setError] = useState("");
  const [picked, setPicked] = useState<string>("");
  const [sort, setSort] = useState<SortKey>("eig_per_cost_unit");

  useEffect(() => {
    let current = true;
    setData(null); setError(""); setPicked("");
    loadExpedition(partition)
      .then((next) => { if (current) setData(next); })
      .catch((problem: unknown) => { if (current) setError(problem instanceof Error ? problem.message : "Could not load the plan."); });
    return () => { current = false; };
  }, [partition]);

  if (error) return <div className="mx-auto max-w-7xl px-5 py-10"><ErrorState message={error} /></div>;

  const sites = data ? sortSites(data.selected_sites, sort) : [];
  const site: ExpeditionSite | undefined = sites.find((s) => s.site_id === picked) ?? sites[0];

  return (
    <div className="mx-auto max-w-7xl px-5 py-10 sm:px-8">
      <p className={heading}>Mission 12 · synthetic data · field-verification planning</p>
      <h1 className="mt-2 font-serif text-4xl text-ink">Where should we investigate?</h1>
      <p className="mt-3 max-w-2xl text-sm leading-relaxed text-ink-muted">
        A 30-unit visit budget, spent where a visit is expected to reduce the most uncertainty. BLIND is the operational plan; CAL is for validation. They are alternatives and are never added together.
      </p>
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
        <PartitionToggle value={partition} onChange={setPartition} />
        <Link to="/lab" className="font-mono text-xs text-forest underline hover:text-moss">
          ← Mission 02 Live Evidence Lab (real audio &amp; detection)
        </Link>
      </div>

      {!data || !site ? <LoadingState /> : (
        <>
          <dl className="mt-6 grid gap-4 sm:grid-cols-4">
            {[["Sites to visit", data.n_selected_sites], ["Budget used", `${data.total_cost} of ${data.budget_limit}`], ["Expected information", `${data.total_eig_current_bits} bits`], ["Robust across scenarios", `${data.n_robust_in_plan} of ${data.n_selected_sites}`]].map(([label, value]) => (
              <div key={label} className="border border-sage-border bg-white/50 p-4"><dt className={heading}>{label}</dt><dd className="mt-1 font-serif text-2xl">{value}</dd></div>
            ))}
          </dl>

          <section className="mt-6" aria-label="Schematic regional layout">
            <h2 className={heading}>Schematic layout by region (not a map: the data has no GPS)</h2>
            <div className="mt-3 grid gap-4 md:grid-cols-3">
              {REGIONS.map((region) => (
                <div key={region} className="border-t-4 bg-white/50 p-4" style={{ borderColor: REGION_COLORS[region] }}>
                  <p className="font-mono text-xs">{region} · {data.region_counts[region]} sites · {regionSpend(data.selected_sites, region)} units</p>
                  <div className="mt-3 flex flex-wrap gap-2">
                    {sites.filter((s) => s.region === region).map((s) => (
                      <button key={s.site_id} type="button" onClick={() => setPicked(s.site_id)} aria-pressed={s.site_id === site.site_id}
                        className={`rounded-full border px-2.5 py-1 font-mono text-xs ${s.site_id === site.site_id ? "border-forest bg-forest text-white" : "border-sage-border bg-white"}`}>
                        {s.site_id.replace("SITE-", "")}
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </section>

          <div className="mt-6 grid gap-6 lg:grid-cols-[1.4fr_1fr]">
            <section className="min-w-0 border border-sage-border bg-white/50 p-5">
              <label className={heading}>Sort by{" "}
                <select value={sort} onChange={(e) => setSort(e.target.value as SortKey)} className="ml-2 border border-sage-border bg-white px-2 py-1">
                  <option value="eig_per_cost_unit">value per unit spent</option>
                  <option value="n_loss_suspect_species">possible local losses</option>
                  <option value="mean_ssi_w3">sensor shadow</option>
                </select>
              </label>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="font-mono text-xs text-ink-muted"><tr><th className="py-1">Site</th><th>Cost</th><th>Bits/unit</th><th>Possible losses</th><th>Shadow</th><th>Robustness</th></tr></thead>
                  <tbody>
                    {sites.map((s) => (
                      <tr key={s.site_id} className={`border-t border-sage-border ${s.site_id === site.site_id ? "bg-sage/60" : ""}`}>
                        <td className="py-1.5"><button type="button" onClick={() => setPicked(s.site_id)} className="underline">{s.site_id}</button></td>
                        <td>{s.audit_cost}</td><td>{s.eig_per_cost_unit.toFixed(2)}</td><td>{s.n_loss_suspect_species}</td><td>{s.mean_ssi_w3.toFixed(2)}</td><td className="text-xs">{s.robustness_tier.replace(/_/g, " ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="h-fit border border-sage-border bg-white/70 p-5" aria-live="polite">
              <h2 className={heading}>Why visit {site.site_id}</h2>
              <p className="mt-2 text-sm leading-relaxed">{site.explanation}</p>
              <dl className="mt-3 space-y-1 font-mono text-xs">
                <div className="flex justify-between"><dt>Suspected local losses</dt><dd>{site.n_loss_suspect_species} species</dd></div>
                <div className="flex justify-between"><dt>Possible silent survivors</dt><dd>{site.n_silent_suspect_species} species</dd></div>
                <div className="flex justify-between"><dt>Possible ghost reports</dt><dd>{site.n_ghost_suspect_species} species</dd></div>
                <div className="flex justify-between"><dt>Chosen across sensitivity runs</dt><dd>{Math.round(site.sensitivity_selection_rate * 100)}%</dd></div>
              </dl>
              <p className="mt-3 border-l-2 border-amber pl-3 text-xs">Synthetic scientific demonstration. These are priorities for checking, not confirmed losses or extinctions. Verification accuracy values are assumed.</p>
            </section>
          </div>

          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            <section className="min-w-0 border border-sage-border bg-white/50 p-5" aria-label="Plan comparison">
              <h2 className={heading}>Is the optimised plan actually better?</h2>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="font-mono text-xs text-ink-muted"><tr><th className="py-1">Way of choosing</th><th>Sites</th><th>Cost</th><th>Bits</th></tr></thead>
                  <tbody>
                    {data.baseline_comparison.map((row) => (
                      <tr key={String(row.strategy_label)} className="border-t border-sage-border"><td className="py-1.5">{row.strategy_label}</td><td>{row.n_sites_selected}</td><td>{row.total_cost}</td><td>{Number(row.total_eig_current_bits).toFixed(2)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-2 text-xs text-ink-muted">Random is the average of 500 trials. The figures come from the model itself, not from field results.</p>
            </section>

            <section className="min-w-0 border border-sage-border bg-white/50 p-5" aria-label="Sensitivity scenarios">
              <h2 className={heading}>Does the plan hold if assumptions change?</h2>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="font-mono text-xs text-ink-muted"><tr><th className="py-1">Scenario</th><th>Sites</th><th>Bits</th><th>Overlap with plan</th></tr></thead>
                  <tbody>
                    {data.sensitivity_scenarios.map((row) => (
                      <tr key={String(row.sensitivity_scenario)} className="border-t border-sage-border"><td className="py-1.5">{String(row.sensitivity_scenario).replace(/_/g, " ")}</td><td>{row.n_sites_selected}</td><td>{Number(row.total_eig_current_bits).toFixed(2)}</td><td>{Math.round(Number(row.jaccard_vs_baseline_opt) * 100)}%</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-2 text-xs text-ink-muted">Overlap is the share of sites in common with this plan. It falls to {Math.round(Math.min(...data.sensitivity_scenarios.map((row) => Number(row.jaccard_vs_baseline_opt))) * 100)}% in the worst case, so check the visit costs before relying on the site list.</p>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
