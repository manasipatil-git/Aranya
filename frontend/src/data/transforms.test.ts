import { afterEach, describe, expect, it, vi } from "vitest";
import { clearLoaderCache, loadTrends } from "./loader";
import {
  buildRegionalTrendSeries,
  buildSensitivitySeries,
  buildSsiWaveSeries,
  difficultyTier,
  enrichSpeciesList,
  filterLedgerForSpecies,
  filterSpecies,
  formatNumber,
  formatPercent,
} from "./transforms";
import type {
  GhostLedgerRecord,
  MonitoringSensitivityRow,
  RegionalTrendRow,
  SpeciesData,
} from "../types/aranya";

afterEach(() => {
  clearLoaderCache();
  vi.restoreAllMocks();
});

describe("Stage 4 discovery transforms & safety", () => {
  const trendSample: RegionalTrendRow[] = [
    {
      partition: "CAL_OOF",
      region: "SOUTH",
      wave: "W0",
      n_cells: 200,
      true_occupancy_rate: 0.54,
      dynamic_fp_p_present: 0.533,
      ci95_low: 0.47,
      ci95_high: 0.59,
      any_report_baseline: 0.66,
      repeated_k2_baseline: 0.47,
      simple_occ_no_fp_baseline: 0.67,
    },
    {
      partition: "BLIND_ESTIMATE_ONLY",
      region: "SOUTH",
      wave: "W0",
      n_cells: 200,
      true_occupancy_rate: null,
      dynamic_fp_p_present: 0.542,
      ci95_low: 0.48,
      ci95_high: 0.60,
      any_report_baseline: null,
      repeated_k2_baseline: null,
      simple_occ_no_fp_baseline: null,
    },
  ];

  it("preserves null values and never displays reference occupancy on BLIND", () => {
    const bl = buildRegionalTrendSeries([trendSample[1]!], "BLIND_ESTIMATE_ONLY");
    expect(bl[0]?.SOUTH_hmm).toBe(0.542);
    expect(bl[0]?.SOUTH_true).toBeNull();
    expect(bl[0]?.SOUTH_naive).toBeNull();
    expect(formatPercent(null)).toBe("—");
    expect(formatNumber(null)).toBe("—");
  });

  it("includes reference occupancy only for CAL_OOF", () => {
    const ca = buildRegionalTrendSeries([trendSample[0]!], "CAL_OOF");
    expect(ca[0]?.SOUTH_true).toBe(0.54);
    expect(ca[0]?.CENTRAL_hmm).toBeNull();
  });

  it("builds SSI wave series and preserves missing waves as null", () => {
    const s = buildSsiWaveSeries([
      {
        region: "NORTH",
        wave: "W0",
        mean_ssi: 0.35,
        mean_mig: 0.65,
        mean_miss_risk: 0.04,
        mean_false_report_risk: 0.33,
        mean_usable_visits: 11,
      },
    ]);
    expect(s[0]?.NORTH).toBe(0.35);
    expect(s[0]?.CENTRAL).toBeNull();
    expect(s[3]?.NORTH).toBeNull();
  });

  it("flags unsupported SOUTH W2–W3 Scenario B extrapolation", () => {
    const rowB: MonitoringSensitivityRow = {
      partition: "BLIND",
      analysis_type: "monitoring_condition_sensitivity_frozen_occupancy",
      posterior_recomputed: false,
      scenario_code: "B",
      scenario_name: "f1_firmware_standardised",
      scenario_scope: "firmware_f1_only_valid_visits",
      region: "SOUTH",
      wave: "W2",
      n_valid_obs: 2180,
      observed_raw_report_rate: 0.2248,
      frozen_stage4_occ_mean: 0.5347,
      expected_true_det_rate_p11: 0.2555,
      estimated_false_report_rate_p10: 0.0386,
      model_implied_det_rate: 0.1513,
      delta_vs_model_implied_d_pp: -6.88,
      data_support_status: "extrapolated_no_f1_overlap_in_wave",
      is_causal_estimate: false,
      is_synthetic: true,
    };
    const out = buildSensitivitySeries([rowB], "SOUTH");
    expect(out[2]?.scenBExtrapolated).toBe(true);
    expect(out[0]?.scenBExtrapolated).toBe(false);
  });

  it("filters species by guild and SSI difficulty accurately", () => {
    const spData: SpeciesData = {
      partition: "BLIND",
      species_metadata: [
        { species_id: "SP04", guild: "nocturnal_mammal", audio_suitability: 0.3, camera_suitability: 0.4, conservation_weight: 4 },
        { species_id: "SP10", guild: "understory_bird", audio_suitability: 0.86, camera_suitability: 0.53, conservation_weight: 1 },
      ],
      local_disappearance: [],
      dynamic_model_parameters_cal_only: null,
      ssi_by_species: [
        { species_id: "SP04", mean_ssi: 0.65, mean_mig: 0.35, mean_miss_risk: 0.12, mean_false_report_risk: 0.45, mean_p11: 0.18, mean_p10: 0.06 },
        { species_id: "SP10", mean_ssi: 0.32, mean_mig: 0.68, mean_miss_risk: 0.02, mean_false_report_risk: 0.31, mean_p11: 0.35, mean_p10: 0.04 },
      ],
      status_counts_by_species: [],
      mean_occupancy_by_species_wave: [],
      is_synthetic: true,
    };
    expect(difficultyTier(0.65)).toBe("HIGH");
    expect(difficultyTier(null)).toBeNull();
    const list = enrichSpeciesList(spData);
    expect(filterSpecies(list, "nocturnal_mammal", "ALL").map((i) => i.meta.species_id)).toEqual(["SP04"]);
    expect(filterSpecies(list, "ALL", "HIGH").map((i) => i.meta.species_id)).toEqual(["SP04"]);
    expect(filterSpecies(list, "ALL", "LOWER").map((i) => i.meta.species_id)).toEqual(["SP10"]);
  });

  it("filters lazily loaded ledger strictly by species & status", () => {
    const mk = (sp: string, st: GhostLedgerRecord["ecological_status"]): GhostLedgerRecord => ({
      site_id: "SITE-001",
      species_id: sp,
      region: "NORTH",
      wave: "W3",
      partition: "BLIND",
      scheduled_visits: 12,
      usable_visits: 10,
      zero_effort_visits: 2,
      missing_effort_visits: 0,
      audio_reports: 1,
      camera_reports: 0,
      valid_positive_reports: 1,
      valid_detection_records: 10,
      invalid_detection_records: 2,
      firmware_distribution: "F1:12",
      night_visit_share: 0.33,
      p_present: 0.12,
      p_absent: 0.88,
      p_persistence: null,
      p_colonisation: null,
      p_local_extinction: null,
      state_uncertainty: 0.32,
      parameter_uncertainty: 0.03,
      bootstrap_interval_lower: 0.07,
      bootstrap_interval_upper: 0.19,
      model_sensitivity: 0.01,
      monitoring_information: 2.1,
      estimated_miss_risk: 0.1,
      estimated_false_report_risk: 0.3,
      ecological_status: st,
      explanation: "Test record",
      is_synthetic: true,
      cleaning_flags: null,
      source_record_references: "ref",
    });
    const out = filterLedgerForSpecies(
      [mk("SP04", "ghost_report_suspect"), mk("SP04", "unresolved"), mk("SP01", "ghost_report_suspect")],
      "SP04",
      "ghost_report_suspect",
    );
    expect(out).toHaveLength(1);
    expect(out[0]?.species_id).toBe("SP04");
  });

  it("caches partition fetches so repeated calls do not re-fetch", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ partition: "BLIND", trends_partition_key: "BLIND_ESTIMATE_ONLY" }),
    } as Response);
    await loadTrends("BLIND_ESTIMATE_ONLY");
    await loadTrends("BLIND_ESTIMATE_ONLY");
    expect(spy).toHaveBeenCalledTimes(1);
    expect(spy).toHaveBeenCalledWith("/data/blind/trends.json", expect.any(Object));
  });
});
