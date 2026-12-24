import { describe, expect, it } from "vitest";
import blind from "../../public/data/blind/expedition.json";
import cal from "../../public/data/cal/expedition.json";
import type { ExpeditionData } from "../types/aranya";
import { regionSpend, sortSites } from "./investigate";

const load = (folder: "blind" | "cal") => (folder === "blind" ? blind : cal) as unknown as ExpeditionData;

describe("expedition plans", () => {
  for (const folder of ["blind", "cal"] as const) {
    it(`${folder} plan stays within its own budget`, () => {
      const plan = load(folder);
      const spend = (["CENTRAL", "NORTH", "SOUTH"] as const).reduce((t, r) => t + regionSpend(plan.selected_sites, r), 0);
      expect(spend).toBe(plan.total_cost);
      expect(plan.total_cost).toBeLessThanOrEqual(plan.budget_limit);
      expect(plan.selected_sites).toHaveLength(plan.n_selected_sites);
      expect(plan.selected_sites.every((s) => s.is_synthetic)).toBe(true);
    });
  }

  it("sorting never drops or invents a site", () => {
    const sites = load("blind").selected_sites;
    const sorted = sortSites(sites, "mean_ssi_w3");
    expect(sorted.map((s) => s.site_id).sort()).toEqual(sites.map((s) => s.site_id).sort());
    expect(sorted[0]!.mean_ssi_w3).toBeGreaterThanOrEqual(sorted[sorted.length - 1]!.mean_ssi_w3);
  });
});
