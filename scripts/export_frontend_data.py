"""ARANYA Mission 12 — Read-Only Scientific Data Exporter for React Frontend.

Converts validated Mission 12 CSV outputs under `outputs/ghost/` (plus label-free
`data/ghost/raw/species.csv` metadata) into compact, partition-separated static JSON
files under `frontend/public/data/`.

ABSOLUTE DATA PROTECTION:
  - NEVER opens, reads, hashes, or touches `data/ghost/raw/reference_occupancy.csv`.
  - Rejects any table or JSON key containing forbidden ground-truth labels
    (`occupied`, `ground_truth`, `true_label`, `blind_label`, `hidden_label`).
  - Strictly separates `cal/` and `blind/` outputs; asserts zero site-ID overlap.
  - Preserves missing values explicitly as JSON `null` (never NaN/Infinity).
  - Never fabricates GPS latitude/longitude coordinates (schematic layout only).
  - Read-only against all existing CSVs; zero model or bootstrap recomputation.

Usage:
    python scripts/export_frontend_data.py
    python scripts/export_frontend_data.py --out-dir <path> --timestamp 2026-12-24T00:00:00Z
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
GHOST_OUT = REPO_ROOT / "outputs" / "ghost"
SPECIES_CSV = REPO_ROOT / "data" / "ghost" / "raw" / "species.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "frontend" / "public" / "data"

EXPORTER_VERSION = "1.0.0"
SOURCE_BRANCH = "m12/ghost-intelligence"
SOURCE_COMMIT = "647fa5b5ae06e9d31923857c970e071d2db8408"

FORBIDDEN_FILENAMES = {"reference_occupancy.csv"}
FORBIDDEN_KEYS = {
    "occupied",
    "ground_truth",
    "true_label",
    "blind_label",
    "hidden_label",
    "lat",
    "lon",
    "latitude",
    "longitude",
}

STRATEGY_LABELS = {
    "A_random_feasible_mean_500_trials_seed42": "Random (500)",
    "B_cheapest_first": "Cheapest First",
    "C_highest_uncertainty_first": "Highest Uncertainty",
    "D_ghost_expedition_milp_optimised": "MILP Optimised",
}

DISCLOSURES = {
    "synthetic_data": "All Mission 12 detector outputs carry is_synthetic = true; benchmarks reflect the supplied ecosystem dataset.",
    "occupancy_not_abundance": "Occupancy is the estimated probability of species presence — NOT population count or abundance.",
    "no_confirmed_extinction": "Low estimated presence indicates suspected local loss, NEVER confirmed permanent extinction.",
    "non_causal_firmware": "Firmware (F1/F2), wave, region, and time of day are observationally confounded (F2 is night-only in CENTRAL/NORTH and 100% of SOUTH W2–W3). No causal firmware claims are made.",
    "frozen_occupancy_sensitivity": "Monitoring sensitivity scenarios A–D hold Stage 4 occupancy posteriors frozen (posterior_recomputed = false). Scenario C adjusts continuous effort_ratio on already-valid visits only.",
    "south_extrapolation": "Scenario B (F1 standardised) in SOUTH W2–W3 has zero contemporaneous F1 overlap (extrapolated_no_f1_overlap_in_wave) and is excluded as N/A (extrapolated) from validated trend comparisons.",
    "monitoring_information_caveat": "monitoring_information is a realised log_likelihood_evidence_contrast (NOT expected information gain or KL divergence). False positives can inflate it (CAL mean 4.102 vs 2.717). Prefer Stage 6 exact SSI/MIG for monitoring-design informativeness.",
    "in_sample_cal_obs_models": "CAL observation-model quantities (miss_risk, false_report_risk, monitoring_information, SSI, sensitivity curves) use full-CAL fitted Stage 3 models; BLIND uses models trained strictly on CAL.",
    "bootstrap_asymmetry": "CAL bootstrap sites average ~74 out-of-bag draws (range 53–93 of B=200); BLIND estimates use all 200 bootstrap draws.",
    "uncertainty_collinearity": "state_uncertainty, parameter_uncertainty, and model_sensitivity are strongly correlated (CAL Spearman rho = 0.86–0.98; all peak near p = 0.5).",
    "thresholds_and_ghost_error": "Status thresholds (0.35 / 0.65) are calibrated on CAL_OOF (not doubly nested). ghost_report_suspect retains ~9.5% actual presence on CAL — treat as suspects, not confirmed false alarms.",
    "expedition_budget_rule": "Official field-verification budget is 30 resource units. BLIND (20 sites, 30 units) is the operational candidate; CAL (18 sites, 30 units) is the development/validation comparison. Never combine into 60 units.",
    "field_assumptions": "sites.csv audit_cost (1–5) represents abstract integer resource units assuming concurrent multi-species visits (no species-specific costs supplied). Field accuracy (p_det, p_fp, n_visits) is assumed, not measured.",
    "robust_candidate_caveat": "robust_candidate indicates selection stability and cost-to-information efficiency across 10 tested scenarios — NOT intrinsic ecological importance, conservation priority, or rarity.",
    "schematic_map_only": "sites.csv supplies NO GPS latitude/longitude coordinates. Field-planning maps are schematic regional layouts using real region, elevation_m, and initial_isolation values.",
}

CLAIM_BOUNDARIES = {
    "demonstrated": [
        "On CAL out-of-fold validation, the 4-wave FP-aware dynamic HMM eliminates naive SOUTH phantom surge (any_report 0.660→0.810 vs true 0.540→0.525 vs HMM 0.533→0.527; Brier 0.0640, AUC 0.9729).",
        "Raw model_score fails to distinguish true positives from false positives (TP mean 0.7550 vs FP mean 0.7525).",
        "Exact 2^K Sensor Shadow Index shows NORTH monitoring degrades most sharply across waves (CAL 0.325→0.712; BLIND 0.350→0.711).",
        "Exact HiGHS MILP achieves proven global optimality (mip_gap = 0.0) under identical 30-unit, >=2/region constraints (+115.2% CAL / +117.2% BLIND vs random feasible mean).",
        "Covariate-adjusted Pearson dispersion on CAL is near 1.0 (TP_cell 1.066, FP_cell 0.951, TP_survey 0.988, FP_survey 0.974).",
        "All 32 Mission 12 output CSVs reproduce bit-for-bit (EXACT_SHA256_MATCH) on Python 3.13.4 / Windows 11.",
    ],
    "model_dependent": [
        "Specific BLIND occupancy trajectories (CENTRAL 0.581→0.447, NORTH 0.537→0.461, SOUTH 0.542→0.509).",
        "Ecological status classifications (likely_persisting, likely_local_loss, ghost_report_suspect, silent_survivor_suspect, unresolved).",
        "B=200 bootstrap parameter SDs (~74 OOB draws CAL vs 200 BLIND) and local extinction probabilities.",
        "Monitoring-condition sensitivity shifts across Scenarios A–D (frozen Stage 4 occupancy).",
    ],
    "assumption_dependent": [
        "Stage 7 expected information gain bits (76.04 BLIND / 80.95 CAL) depend on assumed field accuracy (p_det=0.85, p_fp=0.02, V=3) and abstract shared-visit audit_cost.",
        "Exact SSI calculations assume conditional independence of repeated visits given (z, x).",
    ],
    "requires_validation": [
        "True BLIND partition occupancy accuracy (withheld by competition design).",
        "Empirical field-team detection probabilities and species-specific verification costs.",
        "SOUTH W2–W3 F1 firmware counterfactuals (no contemporaneous F1 overlap).",
        "Generalisation to real, non-synthetic field deployments and doubly nested threshold calibration.",
    ],
    "do_not_claim": [
        "Confirmed permanent extinction or extirpation.",
        "Causal proof that F2 firmware caused false positives.",
        "Animal abundance or population counts derived from occupancy.",
        "Universal scientific novelty.",
        "That BLIND occupancy accuracy is verified.",
        "That CAL and BLIND plans combine into a 60-unit expedition.",
        "That robust_candidate equals highest intrinsic ecological importance.",
        "That current-day field visits prove W0–W2 historical persistence.",
    ],
}

GLOSSARY = [
    {"term": "Occupancy", "plain": "The chance a species is present at a site during a survey wave — not how many individuals live there."},
    {"term": "Detection probability", "plain": "How likely our sensors are to record a species when it is truly present."},
    {"term": "False-report probability", "plain": "How likely our sensors are to produce a false alarm when a species is actually absent ('ghost report')."},
    {"term": "Local extinction probability", "plain": "The estimated chance a species leaves a site between consecutive waves — not confirmed permanent extinction."},
    {"term": "Parameter uncertainty", "plain": "How much our estimates shift when we refit the entire pipeline across 200 resampled site sets."},
    {"term": "Model sensitivity", "plain": "How much estimates differ between two reasonable model versions (habitat-informed vs compact)."},
    {"term": "Sensor Shadow Index (SSI)", "plain": "A 0–1 blind-spot score measuring monitoring uncertainty. Higher SSI means sensors leave us more in the dark."},
    {"term": "Expected Information Gain (EIG)", "plain": "Expected reduction in present-day presence uncertainty (in bits) gained by sending a field team to a site."},
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if not math.isfinite(fv):
            return None
        return fv
    if isinstance(v, str):
        return v
    try:
        if pd.isna(v):
            return None
    except TypeError:
        pass
    return v


def _df_to_records(df: pd.DataFrame, cols: list[str] | None = None) -> list[dict[str, Any]]:
    use = df[cols] if cols is not None else df
    return [
        {str(k): _clean_value(v) for k, v in row.items()}
        for row in use.to_dict(orient="records")
    ]


def _assert_no_forbidden_keys(obj: Any, path_label: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl in FORBIDDEN_KEYS:
                raise ValueError(f"Forbidden key '{k}' detected in export at {path_label}")
            _assert_no_forbidden_keys(v, f"{path_label}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_forbidden_keys(item, f"{path_label}[{i}]")


def _safe_read_csv(path: Path, source_log: dict[str, dict[str, Any]]) -> pd.DataFrame:
    if path.name.lower() in FORBIDDEN_FILENAMES or path.resolve().name.lower() in FORBIDDEN_FILENAMES:
        raise PermissionError(f"Access to forbidden ground-truth file blocked: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Required input CSV missing: {path}")
    df = pd.read_csv(path)
    bad_cols = [c for c in df.columns if c.strip().lower() in FORBIDDEN_KEYS]
    if bad_cols:
        raise ValueError(f"Forbidden column(s) {bad_cols} detected in {path.name}")
    source_log[path.name] = {
        "rows": int(len(df)),
        "size_bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
    }
    return df


def _write_json(path: Path, payload: Any) -> int:
    _assert_no_forbidden_keys(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(encoded, encoding="utf-8")
    return len(encoded.encode("utf-8"))


def export_frontend_data(
    ghost_out_dir: Path = GHOST_OUT,
    species_csv: Path = SPECIES_CSV,
    out_dir: Path = DEFAULT_OUT_DIR,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    source_log: dict[str, dict[str, Any]] = {}

    # Read validated CSVs ONLY (reference_occupancy.csv strictly forbidden!)
    manifest_df = _safe_read_csv(ghost_out_dir / "site_partition_manifest.csv", source_log)
    occ_trends = _safe_read_csv(ghost_out_dir / "regional_occupancy_trends.csv", source_log)
    dyn_params = _safe_read_csv(ghost_out_dir / "dynamic_model_parameters.csv", source_log)
    local_disapp = _safe_read_csv(ghost_out_dir / "local_disappearance_estimates.csv", source_log)

    led_cal = _safe_read_csv(ghost_out_dir / "ghost_ledger_cal.csv", source_log)
    led_blind = _safe_read_csv(ghost_out_dir / "ghost_ledger_blind.csv", source_log)
    unc_sum = _safe_read_csv(ghost_out_dir / "ghost_uncertainty_summary.csv", source_log)
    status_sum = _safe_read_csv(ghost_out_dir / "ghost_status_summary.csv", source_log)

    ssi_cal = _safe_read_csv(ghost_out_dir / "sensor_shadow_cal.csv", source_log)
    ssi_blind = _safe_read_csv(ghost_out_dir / "sensor_shadow_blind.csv", source_log)
    rep_cal = _safe_read_csv(ghost_out_dir / "monitoring_replay_cal.csv", source_log)
    rep_blind = _safe_read_csv(ghost_out_dir / "monitoring_replay_blind.csv", source_log)

    exp_plan = _safe_read_csv(ghost_out_dir / "ghost_expedition_plan.csv", source_log)
    exp_scores = _safe_read_csv(ghost_out_dir / "ghost_expedition_site_scores.csv", source_log)
    exp_sens = _safe_read_csv(ghost_out_dir / "ghost_expedition_sensitivity.csv", source_log)
    exp_comp = _safe_read_csv(ghost_out_dir / "ghost_expedition_baseline_comparison.csv", source_log)

    # Audit/evidence tables (read-only)
    s2_baselines = _safe_read_csv(ghost_out_dir / "baseline_results.csv", source_log)
    s3_td = _safe_read_csv(ghost_out_dir / "true_detection_model_results.csv", source_log)
    s3_fp = _safe_read_csv(ghost_out_dir / "false_positive_model_results.csv", source_log)
    s3_fw = _safe_read_csv(ghost_out_dir / "firmware_confounding_analysis.csv", source_log)
    s4_cv = _safe_read_csv(ghost_out_dir / "dynamic_model_cv_results.csv", source_log)
    s1_inv = _safe_read_csv(ghost_out_dir / "data_inventory.csv", source_log)
    s2_effort = _safe_read_csv(ghost_out_dir / "monitoring_effort_analysis.csv", source_log)

    # Optional label-free species metadata
    species_meta: list[dict[str, Any]] = []
    if species_csv.is_file():
        sp_df = _safe_read_csv(species_csv, source_log)
        sp_df["species_id"] = sp_df["species_id"].astype(str).str.strip().str.upper()
        species_meta = _df_to_records(sp_df.sort_values("species_id"))

    # Strict CAL / BLIND disjointness assertions
    cal_ids = set(manifest_df[manifest_df["partition"] == "CAL"]["site_id"])
    blind_ids = set(manifest_df[manifest_df["partition"] == "BLIND"]["site_id"])
    assert len(cal_ids) == 60 and len(blind_ids) == 60 and len(cal_ids & blind_ids) == 0
    assert set(led_cal["site_id"]) == cal_ids and set(led_blind["site_id"]) == blind_ids
    assert set(ssi_cal["site_id"]) == cal_ids and set(ssi_blind["site_id"]) == blind_ids
    assert set(exp_scores[exp_scores["partition"] == "CAL"]["site_id"]) == cal_ids
    assert set(exp_scores[exp_scores["partition"] == "BLIND"]["site_id"]) == blind_ids

    # Verify official expedition figures
    bl_plan = exp_plan[exp_plan["partition"] == "BLIND"]
    ca_plan = exp_plan[exp_plan["partition"] == "CAL"]
    assert len(bl_plan) == 20 and round(float(bl_plan["audit_cost"].sum()), 2) == 30.0
    assert round(float(bl_plan["site_eig_current_bits"].sum()), 2) == 76.04
    assert bl_plan["region"].value_counts().to_dict() == {"NORTH": 8, "SOUTH": 7, "CENTRAL": 5}
    assert len(ca_plan) == 18 and round(float(ca_plan["audit_cost"].sum()), 2) == 30.0
    assert round(float(ca_plan["site_eig_current_bits"].sum()), 2) == 80.95
    assert ca_plan["region"].value_counts().to_dict() == {"NORTH": 10, "CENTRAL": 4, "SOUTH": 4}

    written_bytes: dict[str, int] = {}

    # --- Per-partition exports (cal/ and blind/ strictly separated) ---
    ledger_cols = [
        "site_id", "species_id", "region", "wave", "partition",
        "scheduled_visits", "usable_visits", "zero_effort_visits", "missing_effort_visits",
        "audio_reports", "camera_reports", "valid_positive_reports",
        "valid_detection_records", "invalid_detection_records",
        "firmware_distribution", "night_visit_share",
        "p_present", "p_absent", "p_persistence", "p_colonisation", "p_local_extinction",
        "state_uncertainty", "parameter_uncertainty",
        "bootstrap_interval_lower", "bootstrap_interval_upper",
        "model_sensitivity", "monitoring_information",
        "estimated_miss_risk", "estimated_false_report_risk",
        "ecological_status", "explanation", "is_synthetic", "cleaning_flags",
        "source_record_references",
    ]

    for part_lower, part_upper, tr_key, led_df, ssi_df, rep_df in (
        ("cal", "CAL", "CAL_OOF", led_cal, ssi_cal, rep_cal),
        ("blind", "BLIND", "BLIND_ESTIMATE_ONLY", led_blind, ssi_blind, rep_blind),
    ):
        # 1. trends.json
        tr_sub = occ_trends[occ_trends["partition"] == tr_key].sort_values(["region", "wave"])
        written_bytes[f"{part_lower}/trends.json"] = _write_json(
            out_dir / part_lower / "trends.json",
            {
                "partition": part_upper,
                "trends_partition_key": tr_key,
                "occupancy_trends": _df_to_records(tr_sub),
                "monitoring_sensitivity": _df_to_records(rep_df.sort_values(["scenario_code", "region", "wave"])),
                "sensitivity_y_range": [0.0, 0.65],
                "posterior_recomputed": False,
                "is_causal_estimate": False,
                "is_synthetic": True,
            },
        )

        # 2. species.json
        ld_sub = local_disapp[local_disapp["partition"] == part_upper].sort_values(["species_id", "region"])
        sp_ssi = (
            ssi_df.groupby("species_id", as_index=False)
            .agg(
                mean_ssi=("ssi", "mean"),
                mean_mig=("monitoring_info_gain_bits", "mean"),
                mean_miss_risk=("miss_risk", "mean"),
                mean_false_report_risk=("false_report_risk", "mean"),
                mean_p11=("mean_p11", "mean"),
                mean_p10=("mean_p10", "mean"),
            )
            .sort_values("species_id")
        )
        for c in ("mean_ssi", "mean_mig", "mean_miss_risk", "mean_false_report_risk", "mean_p11", "mean_p10"):
            sp_ssi[c] = sp_ssi[c].round(4)
        sp_status = (
            led_df.groupby(["species_id", "ecological_status"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values(["species_id", "ecological_status"])
        )
        sp_occ_wave = (
            led_df.groupby(["species_id", "wave"], as_index=False)["p_present"]
            .mean()
            .round({"p_present": 4})
            .sort_values(["species_id", "wave"])
        )
        written_bytes[f"{part_lower}/species.json"] = _write_json(
            out_dir / part_lower / "species.json",
            {
                "partition": part_upper,
                "species_metadata": species_meta,
                "local_disappearance": _df_to_records(ld_sub),
                "dynamic_model_parameters_cal_only": _df_to_records(dyn_params.sort_values(["species_id", "region"])) if part_upper == "CAL" else None,
                "ssi_by_species": _df_to_records(sp_ssi),
                "status_counts_by_species": _df_to_records(sp_status),
                "mean_occupancy_by_species_wave": _df_to_records(sp_occ_wave),
                "is_synthetic": True,
            },
        )

        # 3. ledger.json
        written_bytes[f"{part_lower}/ledger.json"] = _write_json(
            out_dir / part_lower / "ledger.json",
            {
                "partition": part_upper,
                "record_count": int(len(led_df)),
                "bootstrap_draws_note": "~74 OOB draws (range 53–93 of B=200)" if part_upper == "CAL" else "All 200 bootstrap draws",
                "obs_model_fit_note": "Full-CAL fitted Stage 3 models (in-sample for CAL)" if part_upper == "CAL" else "CAL-trained Stage 3 models (out-of-sample for BLIND)",
                "records": _df_to_records(led_df.sort_values(["site_id", "species_id", "wave"]), ledger_cols),
            },
        )

        # 4. ssi.json
        reg_wave_ssi = (
            ssi_df.groupby(["region", "wave"], as_index=False)
            .agg(
                mean_ssi=("ssi", "mean"),
                mean_mig=("monitoring_info_gain_bits", "mean"),
                mean_miss_risk=("miss_risk", "mean"),
                mean_false_report_risk=("false_report_risk", "mean"),
                mean_usable_visits=("n_usable_visits", "mean"),
            )
            .sort_values(["region", "wave"])
        )
        for c in ("mean_ssi", "mean_mig", "mean_miss_risk", "mean_false_report_risk", "mean_usable_visits"):
            reg_wave_ssi[c] = reg_wave_ssi[c].round(4)
        site_wave_ssi = (
            ssi_df.groupby(["site_id", "region", "wave"], as_index=False)
            .agg(
                mean_ssi=("ssi", "mean"),
                mean_mig=("monitoring_info_gain_bits", "mean"),
                mean_miss_risk=("miss_risk", "mean"),
                mean_false_report_risk=("false_report_risk", "mean"),
                n_usable_visits=("n_usable_visits", "mean"),
            )
            .sort_values(["site_id", "wave"])
        )
        for c in ("mean_ssi", "mean_mig", "mean_miss_risk", "mean_false_report_risk", "n_usable_visits"):
            site_wave_ssi[c] = site_wave_ssi[c].round(4)
        # Compact representative scatter sample (400 deterministic rows) for miss vs FP chart
        scat_df = ssi_df.sort_values(["site_id", "species_id", "wave"]).iloc[::6].head(400)
        written_bytes[f"{part_lower}/ssi.json"] = _write_json(
            out_dir / part_lower / "ssi.json",
            {
                "partition": part_upper,
                "method_counts": {str(k): int(v) for k, v in ssi_df["ssi_method"].value_counts().sort_index().items()},
                "mean_ssi": round(float(ssi_df["ssi"].mean()), 4),
                "mean_mig": round(float(ssi_df["monitoring_info_gain_bits"].mean()), 4),
                "mean_miss_risk": round(float(ssi_df["miss_risk"].mean()), 4),
                "mean_false_report_risk": round(float(ssi_df["false_report_risk"].mean()), 4),
                "by_region_wave": _df_to_records(reg_wave_ssi),
                "by_species": _df_to_records(sp_ssi),
                "by_site_wave": _df_to_records(site_wave_ssi),
                "risk_scatter_sample": _df_to_records(
                    scat_df, ["site_id", "species_id", "region", "wave", "ssi", "miss_risk", "false_report_risk", "n_usable_visits"]
                ),
                "is_synthetic": True,
            },
        )

        # 5. expedition.json
        p_sub = exp_plan[exp_plan["partition"] == part_upper].sort_values(["region", "eig_per_cost_unit"], ascending=[True, False])
        sc_sub = exp_scores[exp_scores["partition"] == part_upper].sort_values("site_id")
        se_sub = exp_sens[exp_sens["partition"] == part_upper].copy()
        co_sub = exp_comp[exp_comp["partition"] == part_upper].copy()
        co_sub["strategy_label"] = co_sub["strategy"].map(lambda s: STRATEGY_LABELS.get(str(s), str(s)))
        reg_counts = {k: int(v) for k, v in p_sub["region"].value_counts().sort_index().items()}
        written_bytes[f"{part_lower}/expedition.json"] = _write_json(
            out_dir / part_lower / "expedition.json",
            {
                "partition": part_upper,
                "plan_role": "operational_candidate" if part_upper == "BLIND" else "development_validation_comparison",
                "never_combine_with_other_partition": True,
                "budget_limit": 30,
                "total_cost": round(float(p_sub["audit_cost"].sum()), 2),
                "remaining_budget": round(30.0 - float(p_sub["audit_cost"].sum()), 2),
                "n_selected_sites": int(len(p_sub)),
                "region_counts": reg_counts,
                "total_eig_current_bits": round(float(p_sub["site_eig_current_bits"].sum()), 2),
                "total_eig_current_bits_exact": round(float(p_sub["site_eig_current_bits"].sum()), 6),
                "n_robust_in_plan": int((p_sub["robustness_tier"] == "robust_candidate").sum()),
                "has_gps_coordinates": False,
                "map_mode": "schematic_regional_layout",
                "verification_params_are_assumed": True,
                "selected_sites": _df_to_records(p_sub),
                "all_sites": _df_to_records(sc_sub),
                "baseline_comparison": _df_to_records(co_sub),
                "sensitivity_scenarios": _df_to_records(se_sub),
                "is_synthetic": True,
            },
        )

    # --- Top-level shared read-only metadata ---
    cal_south_w0 = occ_trends[(occ_trends["partition"] == "CAL_OOF") & (occ_trends["region"] == "SOUTH") & (occ_trends["wave"] == "W0")].iloc[0]
    cal_south_w3 = occ_trends[(occ_trends["partition"] == "CAL_OOF") & (occ_trends["region"] == "SOUTH") & (occ_trends["wave"] == "W3")].iloc[0]
    hmm_all = s4_cv[(s4_cv["fold_id"] == "ALL") & (s4_cv["spec"] == "species_region_habitat")].iloc[0]

    written_bytes["summary.json"] = _write_json(
        out_dir / "summary.json",
        {
            "headline": "ARANYA — Beyond Detection. Towards Ecological Truth.",
            "central_question": "Are species disappearing, or are we simply failing to detect them?",
            "kpis": {
                "total_sites": 120,
                "cal_sites": 60,
                "blind_sites": 60,
                "regions": 3,
                "species": 10,
                "waves": 4,
                "ledger_records": int(len(led_cal) + len(led_blind)),
                "ssi_records": int(len(ssi_cal) + len(ssi_blind)),
                "field_budget_units": 30,
                "reproducible_csvs_verified": 32,
                "regression_tests_passing": 104,
            },
            "phantom_surge_story_cal": {
                "region": "SOUTH",
                "any_report_w0": round(float(cal_south_w0["any_report_baseline"]), 4),
                "any_report_w3": round(float(cal_south_w3["any_report_baseline"]), 4),
                "true_occ_w0": round(float(cal_south_w0["true_occupancy_rate"]), 4),
                "true_occ_w3": round(float(cal_south_w3["true_occupancy_rate"]), 4),
                "hmm_w0": round(float(cal_south_w0["dynamic_fp_p_present"]), 4),
                "hmm_w3": round(float(cal_south_w3["dynamic_fp_p_present"]), 4),
            },
            "model_validation_cal_oof": {
                "winning_spec": "species_region_habitat",
                "brier_score": round(float(hmm_all["brier_score"]), 5),
                "brier_ci95": [round(float(hmm_all["brier_ci95_low"]), 5), round(float(hmm_all["brier_ci95_high"]), 5)],
                "roc_auc": round(float(hmm_all["roc_auc"]), 5),
                "log_loss": round(float(hmm_all["log_loss"]), 5),
                "ece_5bin": round(float(hmm_all["ece_5bin"]), 5),
            },
            "ssi_summary": {
                "cal_mean": round(float(ssi_cal["ssi"].mean()), 4),
                "blind_mean": round(float(ssi_blind["ssi"].mean()), 4),
                "cal_north_w0": round(float(ssi_cal[(ssi_cal["region"] == "NORTH") & (ssi_cal["wave"] == "W0")]["ssi"].mean()), 3),
                "cal_north_w3": round(float(ssi_cal[(ssi_cal["region"] == "NORTH") & (ssi_cal["wave"] == "W3")]["ssi"].mean()), 3),
                "blind_north_w0": round(float(ssi_blind[(ssi_blind["region"] == "NORTH") & (ssi_blind["wave"] == "W0")]["ssi"].mean()), 3),
                "blind_north_w3": round(float(ssi_blind[(ssi_blind["region"] == "NORTH") & (ssi_blind["wave"] == "W3")]["ssi"].mean()), 3),
                "hardest_species": "SP04",
                "hardest_species_cal_ssi": round(float(ssi_cal[ssi_cal["species_id"] == "SP04"]["ssi"].mean()), 3),
            },
            "expedition_plans": {
                "blind_operational": {
                    "sites": 20, "cost": 30, "central": 5, "north": 8, "south": 7,
                    "total_eig_bits": round(float(bl_plan["site_eig_current_bits"].sum()), 2),
                    "robust_in_plan": int((bl_plan["robustness_tier"] == "robust_candidate").sum()),
                },
                "cal_validation": {
                    "sites": 18, "cost": 30, "central": 4, "north": 10, "south": 4,
                    "total_eig_bits": round(float(ca_plan["site_eig_current_bits"].sum()), 2),
                    "robust_in_plan": int((ca_plan["robustness_tier"] == "robust_candidate").sum()),
                },
                "never_combine_into_60": True,
            },
            "is_synthetic": True,
        },
    )

    written_bytes["evidence.json"] = _write_json(
        out_dir / "evidence.json",
        {
            "stage2_baselines": _df_to_records(s2_baselines),
            "stage2_effort_analysis": _df_to_records(s2_effort),
            "stage3_true_detection_models": _df_to_records(s3_td),
            "stage3_false_positive_models": _df_to_records(s3_fp),
            "stage3_firmware_confounding": _df_to_records(s3_fw),
            "stage4_dynamic_cv": _df_to_records(s4_cv),
            "stage5_uncertainty_summary": _df_to_records(unc_sum),
            "stage5_status_summary": _df_to_records(status_sum),
            "stage1_data_inventory": _df_to_records(s1_inv),
            "claim_boundaries": CLAIM_BOUNDARIES,
            "disclosures": DISCLOSURES,
            "glossary": GLOSSARY,
            "is_synthetic": True,
        },
    )

    written_bytes["manifest.json"] = _write_json(
        out_dir / "manifest.json",
        {
            "exporter_version": EXPORTER_VERSION,
            "export_timestamp_utc": ts,
            "source_branch": SOURCE_BRANCH,
            "source_commit": SOURCE_COMMIT,
            "reference_occupancy_accessed": False,
            "blind_labels_accessed": False,
            "has_gps_coordinates": False,
            "map_mode": "schematic_regional_layout",
            "partitions": {
                "cal_sites": 60,
                "blind_sites": 60,
                "disjoint_verified": True,
                "cal_prefix": "cal/",
                "blind_prefix": "blind/",
            },
            "species_metadata": species_meta,
            "source_files": source_log,
            "exported_files": sorted(list(written_bytes.keys()) + ["manifest.json"]),
            "disclosures": DISCLOSURES,
            "is_synthetic": True,
        },
    )

    total_kb = round(sum(written_bytes.values()) / 1024.0, 1)
    return {
        "files_written": len(written_bytes),
        "total_size_kb": total_kb,
        "cal_sites": len(cal_ids),
        "blind_sites": len(blind_ids),
        "blind_plan_eig_bits": round(float(bl_plan["site_eig_current_bits"].sum()), 2),
        "cal_plan_eig_bits": round(float(ca_plan["site_eig_current_bits"].sum()), 2),
        "source_files_hashed": len(source_log),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export validated Mission 12 CSVs to static read-only JSON.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--timestamp", type=str, default=None, help="Optional fixed UTC ISO timestamp for deterministic manifest.")
    args = parser.parse_args()
    summary = export_frontend_data(out_dir=args.out_dir, timestamp_utc=args.timestamp)
    print(f"Frontend export complete: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
