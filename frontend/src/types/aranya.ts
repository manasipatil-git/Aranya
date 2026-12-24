/**
 * ARANYA Mission 12 — Strict TypeScript interfaces matching Stage 2 JSON exports.
 *
 * Notice:
 *  - Exact partition keys: "CAL_OOF" | "BLIND_ESTIMATE_ONLY"
 *  - Nullable numeric fields preserve JSON `null` (never coerced to 0).
 *  - Zero ground-truth occupancy labels or GPS coordinates exist anywhere in these types.
 */

export type PartitionKey = "CAL_OOF" | "BLIND_ESTIMATE_ONLY";
export type PartitionCode = "CAL" | "BLIND";
export type RegionCode = "CENTRAL" | "NORTH" | "SOUTH";
export type WaveCode = "W0" | "W1" | "W2" | "W3";
export type EcologicalStatus =
  | "likely_persisting"
  | "likely_local_loss"
  | "ghost_report_suspect"
  | "silent_survivor_suspect"
  | "unresolved";
export type RobustnessTier = "robust_candidate" | "moderate_robustness" | "scenario_specific";

export interface SourceFileMeta {
  rows: number;
  size_bytes: number;
  sha256: string;
}

export interface SpeciesMetadata {
  species_id: string;
  guild: string;
  audio_suitability: number;
  camera_suitability: number;
  conservation_weight: number;
}

export interface ManifestData {
  exporter_version: string;
  export_timestamp_utc: string;
  source_branch: string;
  source_commit: string;
  reference_occupancy_accessed: false;
  blind_labels_accessed: false;
  has_gps_coordinates: false;
  map_mode: "schematic_regional_layout";
  partitions: {
    cal_sites: number;
    blind_sites: number;
    disjoint_verified: boolean;
    cal_prefix: "cal/";
    blind_prefix: "blind/";
  };
  species_metadata: SpeciesMetadata[];
  source_files: Record<string, SourceFileMeta>;
  exported_files: string[];
  disclosures: Record<string, string>;
  is_synthetic: true;
}

export interface ExpeditionPlanSummary {
  sites: number;
  cost: number;
  central: number;
  north: number;
  south: number;
  total_eig_bits: number;
  robust_in_plan: number;
}

export interface SummaryData {
  headline: string;
  central_question: string;
  kpis: {
    total_sites: number;
    cal_sites: number;
    blind_sites: number;
    regions: number;
    species: number;
    waves: number;
    ledger_records: number;
    ssi_records: number;
    field_budget_units: number;
    reproducible_csvs_verified: number;
    regression_tests_passing: number;
  };
  phantom_surge_story_cal: {
    region: RegionCode;
    any_report_w0: number;
    any_report_w3: number;
    true_occ_w0: number;
    true_occ_w3: number;
    hmm_w0: number;
    hmm_w3: number;
  };
  model_validation_cal_oof: {
    winning_spec: string;
    brier_score: number;
    brier_ci95: [number, number];
    roc_auc: number;
    log_loss: number;
    ece_5bin: number;
  };
  ssi_summary: {
    cal_mean: number;
    blind_mean: number;
    cal_north_w0: number;
    cal_north_w3: number;
    blind_north_w0: number;
    blind_north_w3: number;
    hardest_species: string;
    hardest_species_cal_ssi: number;
  };
  expedition_plans: {
    blind_operational: ExpeditionPlanSummary;
    cal_validation: ExpeditionPlanSummary;
    never_combine_into_60: true;
  };
  is_synthetic: true;
}

export interface RegionalTrendRow {
  partition: PartitionKey;
  region: RegionCode;
  wave: WaveCode;
  n_cells: number;
  true_occupancy_rate: number | null;
  dynamic_fp_p_present: number;
  ci95_low: number;
  ci95_high: number;
  any_report_baseline: number | null;
  repeated_k2_baseline: number | null;
  simple_occ_no_fp_baseline: number | null;
}

export interface MonitoringSensitivityRow {
  partition: PartitionCode;
  analysis_type: string;
  posterior_recomputed: boolean;
  scenario_code: "A" | "B" | "C" | "D";
  scenario_name: string;
  scenario_scope: string;
  region: RegionCode;
  wave: WaveCode;
  n_valid_obs: number;
  observed_raw_report_rate: number;
  frozen_stage4_occ_mean: number;
  expected_true_det_rate_p11: number;
  estimated_false_report_rate_p10: number;
  model_implied_det_rate: number;
  delta_vs_model_implied_d_pp: number;
  data_support_status: string;
  is_causal_estimate: boolean;
  is_synthetic: boolean;
}

export interface TrendsData {
  partition: PartitionCode;
  trends_partition_key: PartitionKey;
  occupancy_trends: RegionalTrendRow[];
  monitoring_sensitivity: MonitoringSensitivityRow[];
  sensitivity_y_range: [number, number];
  posterior_recomputed: false;
  is_causal_estimate: false;
  is_synthetic: true;
}

export interface LocalDisappearanceRow {
  partition: PartitionCode;
  region: RegionCode;
  species_id: string;
  mean_p_persist: number;
  mean_p_local_extinction: number;
  mean_p_colonise: number;
  mean_p_present_w1_w3: number;
}

export interface SpeciesSsiRow {
  species_id: string;
  mean_ssi: number;
  mean_mig: number;
  mean_miss_risk: number;
  mean_false_report_risk: number;
  mean_p11: number;
  mean_p10: number;
}

export interface SpeciesData {
  partition: PartitionCode;
  species_metadata: SpeciesMetadata[];
  local_disappearance: LocalDisappearanceRow[];
  dynamic_model_parameters_cal_only: Array<Record<string, string | number | null>> | null;
  ssi_by_species: SpeciesSsiRow[];
  status_counts_by_species: Array<{ species_id: string; ecological_status: EcologicalStatus; count: number }>;
  mean_occupancy_by_species_wave: Array<{ species_id: string; wave: WaveCode; p_present: number }>;
  is_synthetic: true;
}

export interface GhostLedgerRecord {
  site_id: string;
  species_id: string;
  region: RegionCode;
  wave: WaveCode;
  partition: PartitionCode;
  scheduled_visits: number;
  usable_visits: number;
  zero_effort_visits: number;
  missing_effort_visits: number;
  audio_reports: number;
  camera_reports: number;
  valid_positive_reports: number;
  valid_detection_records: number;
  invalid_detection_records: number;
  firmware_distribution: string;
  night_visit_share: number;
  p_present: number;
  p_absent: number;
  p_persistence: number | null;
  p_colonisation: number | null;
  p_local_extinction: number | null;
  state_uncertainty: number;
  parameter_uncertainty: number | null;
  bootstrap_interval_lower: number | null;
  bootstrap_interval_upper: number | null;
  model_sensitivity: number;
  monitoring_information: number;
  estimated_miss_risk: number;
  estimated_false_report_risk: number;
  ecological_status: EcologicalStatus;
  explanation: string;
  is_synthetic: boolean;
  cleaning_flags: string | null;
  source_record_references: string;
}

export interface GhostLedgerData {
  partition: PartitionCode;
  record_count: number;
  bootstrap_draws_note: string;
  obs_model_fit_note: string;
  records: GhostLedgerRecord[];
}

export interface SsiData {
  partition: PartitionCode;
  method_counts: Record<string, number>;
  mean_ssi: number;
  mean_mig: number;
  mean_miss_risk: number;
  mean_false_report_risk: number;
  by_region_wave: Array<{
    region: RegionCode;
    wave: WaveCode;
    mean_ssi: number;
    mean_mig: number;
    mean_miss_risk: number;
    mean_false_report_risk: number;
    mean_usable_visits: number;
  }>;
  by_species: SpeciesSsiRow[];
  by_site_wave: Array<{
    site_id: string;
    region: RegionCode;
    wave: WaveCode;
    mean_ssi: number;
    mean_mig: number;
    mean_miss_risk: number;
    mean_false_report_risk: number;
    n_usable_visits: number;
  }>;
  risk_scatter_sample: Array<{
    site_id: string;
    species_id: string;
    region: RegionCode;
    wave: WaveCode;
    ssi: number;
    miss_risk: number;
    false_report_risk: number;
    n_usable_visits: number;
  }>;
  is_synthetic: true;
}

export interface ExpeditionSite {
  site_id: string;
  region: RegionCode;
  partition: PartitionCode;
  supplied_audit_cost: number;
  audit_cost: number;
  elevation_m: number;
  initial_isolation: number;
  site_eig_current_bits: number;
  site_prior_entropy_w3_bits: number;
  mean_prior_entropy_w3_bits: number;
  site_indirect_loss_ev_bits: number;
  mean_hist_entropy_w0_w2_bits: number;
  mean_param_uncertainty_w3: number;
  mean_model_sensitivity_w3: number;
  mean_ssi_w3: number;
  n_loss_suspect_species: number;
  n_ghost_suspect_species: number;
  n_silent_suspect_species: number;
  n_unresolved_species: number;
  conservation_mode: string;
  verification_scenario: string;
  verification_params_are_assumed: boolean;
  objective_value: number;
  eig_per_cost_unit: number;
  objective_per_cost_unit: number;
  main_species_of_interest: string;
  source_reference: string;
  is_synthetic: boolean;
  explanation: string;
  selected_in_baseline_plan: boolean;
  sensitivity_selection_rate: number;
  robustness_tier: RobustnessTier;
  budget_limit?: number;
  remaining_budget?: number;
}

export interface ExpeditionData {
  partition: PartitionCode;
  plan_role: "operational_candidate" | "development_validation_comparison";
  never_combine_with_other_partition: true;
  budget_limit: number;
  total_cost: number;
  remaining_budget: number;
  n_selected_sites: number;
  region_counts: Record<RegionCode, number>;
  total_eig_current_bits: number;
  total_eig_current_bits_exact: number;
  n_robust_in_plan: number;
  has_gps_coordinates: false;
  map_mode: "schematic_regional_layout";
  verification_params_are_assumed: true;
  selected_sites: ExpeditionSite[];
  all_sites: ExpeditionSite[];
  baseline_comparison: Array<Record<string, string | number | null>>;
  sensitivity_scenarios: Array<Record<string, string | number | null>>;
  is_synthetic: true;
}

export interface EvidenceData {
  stage2_baselines: Array<Record<string, string | number | boolean | null>>;
  stage2_effort_analysis: Array<Record<string, string | number | boolean | null>>;
  stage3_true_detection_models: Array<Record<string, string | number | boolean | null>>;
  stage3_false_positive_models: Array<Record<string, string | number | boolean | null>>;
  stage3_firmware_confounding: Array<Record<string, string | number | boolean | null>>;
  stage4_dynamic_cv: Array<Record<string, string | number | boolean | null>>;
  stage5_uncertainty_summary: Array<Record<string, string | number | boolean | null>>;
  stage5_status_summary: Array<Record<string, string | number | boolean | null>>;
  stage1_data_inventory: Array<Record<string, string | number | boolean | null>>;
  claim_boundaries: {
    demonstrated: string[];
    model_dependent: string[];
    assumption_dependent: string[];
    requires_validation: string[];
    do_not_claim: string[];
  };
  disclosures: Record<string, string>;
  glossary: Array<{ term: string; plain: string }>;
  is_synthetic: true;
}
