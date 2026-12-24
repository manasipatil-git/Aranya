import type { ExpeditionSite, RegionCode } from "../types/aranya";

export type SortKey = "eig_per_cost_unit" | "n_loss_suspect_species" | "mean_ssi_w3";

export function sortSites(sites: ExpeditionSite[], key: SortKey): ExpeditionSite[] {
  return [...sites].sort((a, b) => b[key] - a[key] || a.site_id.localeCompare(b.site_id));
}

export function regionSpend(sites: ExpeditionSite[], region: RegionCode): number {
  return sites.filter((s) => s.region === region).reduce((total, s) => total + s.audit_cost, 0);
}
