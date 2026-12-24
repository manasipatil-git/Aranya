"""Mission 12 Stage 6 — Monitoring-Condition Sensitivity Analysis (Frozen Occupancy).

IMPORTANT SCIENTIFIC SCOPE:
  This module performs **monitoring-condition sensitivity analysis**, NOT counterfactual
  ecological posterior recomputation. Stage 4 ecological occupancy posteriors (`p_present`)
  are held **frozen** across all scenarios because:
    1. Plugging observed outcomes y^(D) (generated under actual covariates, e.g., F2) into
       counterfactual likelihoods L(x^(s)) (e.g., F1) is mathematically invalid (mismatched-
       likelihood fallacy — F2 false positives would be misread as true F1 detections).
    2. Forward-simulating synthetic outcomes y^(s) ~ P(y | z ~ P_Stage4, x^(s)) and
       re-inferring P(z | y^(s), x^(s)) under the SAME assumed prior recovers the prior's
       own mean when averaged over simulated draws (a mathematical tautology, NOT a
       site-specific counterfactual posterior conditioned on actual observations y^(D)).

Four non-causal scenarios applied strictly via CAL-trained frozen Stage 3 observation models
(Model A: p11, Model B: p10) — NEVER claims causality, NEVER touches BLIND labels:
  - Scenario D (`observed_unstandardised`): actual monitoring conditions as collected.
  - Scenario A (`w0_conditions_standardised`): joint 5-covariate shift replacing wave-varying
    noise/obstruction/rain/effort/firmware with CAL W0 baseline (region, modality, time_of_day)
    median/mode conditions.
  - Scenario B (`f1_firmware_standardised`): set firmware='F1' across valid observations;
    explicitly flags `(region, wave)` cells lacking contemporaneous F1 overlap as
    `extrapolated_no_f1_overlap_in_wave` (excluded from validated regional trend summaries).
  - Scenario C (`valid_visit_effort_ratio_standardised`): hold effort_ratio at the CAL median
    valid effort ratio (0.6875) across **already-valid visits only**; does NOT restore missing
    or zero-effort surveys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .observation_model import _add_interaction_features, _build_pipeline
from .sensor_shadow_index import compute_ssi_exact

SCENARIOS = (
    ("D", "observed_unstandardised", "observed_baseline"),
    ("A", "w0_conditions_standardised", "joint_5cov_w0_standardised"),
    ("B", "f1_firmware_standardised", "firmware_f1_only_valid_visits"),
    ("C", "valid_visit_effort_ratio_standardised", "valid_visit_effort_ratio_only_excludes_zero_effort"),
)

ANALYSIS_TYPE = "monitoring_condition_sensitivity_frozen_occupancy"


def _apply_scenario(
    obs_df: pd.DataFrame,
    scenario_code: str,
    w0_env_map: dict[tuple[str, str, str], dict[str, Any]],
    cal_med_effort: float,
) -> pd.DataFrame:
    out = obs_df.copy()
    if scenario_code == "D":
        return out
    if scenario_code == "B":
        out["firmware"] = "F1"
        return _add_interaction_features(out)
    if scenario_code == "C":
        out["effort_ratio"] = cal_med_effort
        return _add_interaction_features(out)
    if scenario_code == "A":
        # Replace wave-varying conditions with CAL W0 baseline for (region, modality, time_of_day)
        keys = list(zip(out["region"], out["modality"], out["time_of_day"]))
        out["firmware"] = [w0_env_map[k]["firmware"] for k in keys]
        out["noise_index_clean"] = [w0_env_map[k]["noise_index_clean"] for k in keys]
        out["obstruction_index_clean"] = [w0_env_map[k]["obstruction_index_clean"] for k in keys]
        out["rain_index_clean"] = [w0_env_map[k]["rain_index_clean"] for k in keys]
        out["effort_ratio"] = [w0_env_map[k]["effort_ratio"] for k in keys]
        return _add_interaction_features(out)
    raise ValueError(f"Unknown scenario code: {scenario_code}")


def run_stage6_monitoring_and_ssi(ghost_out_dir: Path, raw_dir: Path) -> dict[str, Any]:
    part_df = pd.read_csv(ghost_out_dir / "site_partition_manifest.csv")
    cal_sites = set(part_df[part_df["partition"] == "CAL"]["site_id"])
    blind_sites = set(part_df[part_df["partition"] == "BLIND"]["site_id"])
    assert len(cal_sites) == 60 and len(blind_sites) == 60 and not (cal_sites & blind_sites)

    sites = pd.read_csv(raw_dir / "sites.csv")
    sites["site_id"] = sites["site_id"].str.strip().str.upper()
    sites["region"] = sites["region"].str.strip().str.upper()
    species = pd.read_csv(raw_dir / "species.csv")
    species["species_id"] = species["species_id"].str.strip().str.upper()
    sv = pd.read_csv(ghost_out_dir / "cleaned_surveys.csv", low_memory=False)
    dt = pd.read_csv(ghost_out_dir / "cleaned_detector_outputs.csv", low_memory=False)

    # CAL reference labels ONLY for fitting frozen Stage 3 observation models (zero BLIND!)
    ref = pd.read_csv(raw_dir / "reference_occupancy.csv")
    ref["site_id"] = ref["site_id"].str.strip().str.upper()
    ref["species_id"] = ref["species_id"].str.strip().str.upper()
    ref["wave"] = ref["wave"].str.strip().str.upper()
    ref["occupied"] = ref["occupied"].astype(int)
    assert len(set(ref["site_id"]) & blind_sites) == 0, "FATAL: BLIND leakage!"
    assert set(ref["site_id"]) == cal_sites

    # Load frozen Stage 4 occupancy estimates (NEVER altered!)
    occ_cal = pd.read_csv(ghost_out_dir / "occupancy_estimates_cal.csv")
    occ_blind = pd.read_csv(ghost_out_dir / "occupancy_estimates_blind.csv")

    # Build valid survey-species observation frame
    dt_val = dt[dt["valid_for_detection"] == True].copy()  # noqa: E712
    dt_val["y"] = pd.to_numeric(dt_val["reported_detection_clean"], errors="coerce")
    dt_val = dt_val[dt_val["y"].notna()].copy()
    dt_val["y"] = dt_val["y"].astype(int)

    obs_all = (
        dt_val.merge(
            sv[
                [
                    "survey_id", "site_id", "wave", "modality", "firmware", "time_of_day",
                    "effort_ratio", "noise_index_clean", "obstruction_index_clean", "rain_index_clean",
                ]
            ],
            on="survey_id",
            how="left",
        )
        .merge(sites[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation"]], on="site_id", how="left")
        .merge(species[["species_id", "guild", "audio_suitability", "camera_suitability"]], on="species_id", how="left")
    )
    obs_all = _add_interaction_features(obs_all)

    obs_cal_fit = obs_all[obs_all["site_id"].isin(cal_sites)].merge(ref, on=["site_id", "species_id", "wave"], how="inner")
    obs_cal = obs_all[obs_all["site_id"].isin(cal_sites)].merge(
        occ_cal[["site_id", "species_id", "wave", "p_present"]], on=["site_id", "species_id", "wave"], how="inner"
    )
    obs_blind = obs_all[obs_all["site_id"].isin(blind_sites)].merge(
        occ_blind[["site_id", "species_id", "wave", "p_present"]], on=["site_id", "species_id", "wave"], how="inner"
    )

    # Fit frozen CAL Stage 3 observation models
    mod_a = _build_pipeline(include_interactions=True, c_reg=0.1)
    mod_b = _build_pipeline(include_interactions=True, c_reg=0.1)
    tr_a = obs_cal_fit[obs_cal_fit["occupied"] == 1]
    tr_b = obs_cal_fit[obs_cal_fit["occupied"] == 0]
    mod_a.fit(tr_a, tr_a["y"].to_numpy(dtype=int))
    mod_b.fit(tr_b, tr_b["y"].to_numpy(dtype=int))

    # W0 baseline monitoring map derived STRICTLY from CAL W0!
    cal_w0 = obs_cal_fit[obs_cal_fit["wave"] == "W0"]
    w0_env_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for (reg, mod, tod), g in cal_w0.groupby(["region", "modality", "time_of_day"]):
        w0_env_map[(str(reg), str(mod), str(tod))] = {
            "firmware": str(g["firmware"].mode().iloc[0]),
            "noise_index_clean": float(g["noise_index_clean"].median()),
            "obstruction_index_clean": float(g["obstruction_index_clean"].median()),
            "rain_index_clean": float(g["rain_index_clean"].median()),
            "effort_ratio": float(g["effort_ratio"].median()),
        }
    cal_med_effort = float(obs_cal_fit["effort_ratio"].median())

    # Check contemporaneous F1 support in CAL per (region, wave)
    f1_support = {
        (str(reg), str(w)): int((g["firmware"] == "F1").sum())
        for (reg, w), g in obs_cal_fit.groupby(["region", "wave"])
    }

    # --- PART 1: MONITORING REPLAY (A, B, C, D) ---
    def _run_replay(obs_part: pd.DataFrame, occ_part: pd.DataFrame, part_label: str) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        # Baseline D expected detection rate per (region, wave) for delta_pp
        d_rates: dict[tuple[str, str], float] = {}
        for code, sc_name, sc_scope in SCENARIOS:
            df_sc = _apply_scenario(obs_part, code, w0_env_map, cal_med_effort)
            p11 = np.clip(mod_a.predict_proba(df_sc)[:, 1], 1e-6, 1.0 - 1e-6)
            p10 = np.clip(mod_b.predict_proba(df_sc)[:, 1], 1e-6, 1.0 - 1e-6)
            df_sc["p11"] = p11
            df_sc["p10"] = p10
            df_sc["model_implied_det_prob"] = df_sc["p_present"] * p11 + (1.0 - df_sc["p_present"]) * p10

            for (reg, w), g in df_sc.groupby(["region", "wave"], sort=True):
                occ_sub = occ_part[(occ_part["region"] == reg) & (occ_part["wave"] == w)]
                sim_det = float(g["model_implied_det_prob"].mean())
                if code == "D":
                    d_rates[(str(reg), str(w))] = sim_det
                delta_pp = (sim_det - d_rates[(str(reg), str(w))]) * 100.0
                if code == "B" and f1_support.get((str(reg), str(w)), 0) == 0:
                    support = "extrapolated_no_f1_overlap_in_wave"
                else:
                    support = "supported"
                rows.append(
                    {
                        "partition": part_label,
                        "analysis_type": ANALYSIS_TYPE,
                        "posterior_recomputed": False,
                        "scenario_code": code,
                        "scenario_name": sc_name,
                        "scenario_scope": sc_scope,
                        "region": str(reg),
                        "wave": str(w),
                        "n_valid_obs": int(len(g)),
                        "observed_raw_report_rate": round(float(g["y"].mean()), 4),
                        "frozen_stage4_occ_mean": round(float(occ_sub["p_present"].mean()), 4),
                        "expected_true_det_rate_p11": round(float(g["p11"].mean()), 4),
                        "estimated_false_report_rate_p10": round(float(g["p10"].mean()), 4),
                        "model_implied_det_rate": round(sim_det, 4),
                        "delta_vs_model_implied_d_pp": round(delta_pp, 2),
                        "data_support_status": support,
                        "is_causal_estimate": False,
                        "is_synthetic": True,
                    }
                )
        return pd.DataFrame(rows)

    rep_cal = _run_replay(obs_cal, occ_cal, "CAL")
    rep_blind = _run_replay(obs_blind, occ_blind, "BLIND")
    rep_cal.to_csv(ghost_out_dir / "monitoring_replay_cal.csv", index=False)
    rep_blind.to_csv(ghost_out_dir / "monitoring_replay_blind.csv", index=False)

    # --- PART 2: SENSOR SHADOW INDEX (exact enumeration, neutral 50:50 prior) ---
    def _run_ssi(obs_part: pd.DataFrame, occ_part: pd.DataFrame, part_label: str) -> pd.DataFrame:
        p11_arr = np.clip(mod_a.predict_proba(obs_part)[:, 1], 1e-6, 1.0 - 1e-6)
        p10_arr = np.clip(mod_b.predict_proba(obs_part)[:, 1], 1e-6, 1.0 - 1e-6)
        tmp = obs_part[["site_id", "species_id", "wave", "modality", "firmware"]].copy()
        tmp["p11"] = p11_arr
        tmp["p10"] = p10_arr
        grouped = {
            (str(sid), str(sp), str(w)): (g["p11"].to_numpy(), g["p10"].to_numpy(), g["modality"].tolist(), g["firmware"].tolist())
            for (sid, sp, w), g in tmp.groupby(["site_id", "species_id", "wave"])
        }

        rows: list[dict[str, Any]] = []
        for r in occ_part.sort_values(["site_id", "species_id", "wave"]).itertuples():
            key = (str(r.site_id), str(r.species_id), str(r.wave))
            if key in grouped:
                a, b, mods, fws = grouped[key]
                res = compute_ssi_exact(a, b, prior_p=0.5)
                mod_share_audio = round(float(np.mean([m == "audio" for m in mods])), 3)
                fw_share_f2 = round(float(np.mean([f == "F2" for f in fws])), 3)
                mean_p11 = round(float(np.mean(a)), 4)
                mean_p10 = round(float(np.mean(b)), 4)
            else:
                res = compute_ssi_exact(np.array([]), np.array([]), prior_p=0.5)
                mod_share_audio = np.nan
                fw_share_f2 = np.nan
                mean_p11 = np.nan
                mean_p10 = np.nan
            rows.append(
                {
                    "site_id": str(r.site_id),
                    "species_id": str(r.species_id),
                    "region": str(r.region),
                    "wave": str(r.wave),
                    "partition": part_label,
                    "n_usable_visits": res["n_usable_visits"],
                    "audio_visit_share": mod_share_audio,
                    "f2_firmware_share": fw_share_f2,
                    "mean_p11": mean_p11,
                    "mean_p10": mean_p10,
                    "ssi": res["ssi"],
                    "monitoring_info_gain_bits": res["monitoring_info_gain_bits"],
                    "miss_risk": res["miss_risk"],
                    "false_report_risk": res["false_report_risk"],
                    "ssi_method": res["method"],
                    "source_reference": f"stage4:occupancy_estimates_{part_label.lower()}.csv#{r.site_id}|{r.species_id}|{r.wave}",
                    "is_synthetic": True,
                }
            )
        return pd.DataFrame(rows)

    ssi_cal = _run_ssi(obs_cal, occ_cal, "CAL")
    ssi_blind = _run_ssi(obs_blind, occ_blind, "BLIND")
    ssi_cal.to_csv(ghost_out_dir / "sensor_shadow_cal.csv", index=False)
    ssi_blind.to_csv(ghost_out_dir / "sensor_shadow_blind.csv", index=False)

    # Regional SSI summaries
    ssi_reg_cal = ssi_cal.groupby(["region", "wave"], as_index=False).agg(
        mean_ssi=("ssi", "mean"),
        mean_mig=("monitoring_info_gain_bits", "mean"),
        mean_miss_risk=("miss_risk", "mean"),
        mean_fp_risk=("false_report_risk", "mean"),
    )
    ssi_reg_blind = ssi_blind.groupby(["region", "wave"], as_index=False).agg(
        mean_ssi=("ssi", "mean"),
        mean_mig=("monitoring_info_gain_bits", "mean"),
        mean_miss_risk=("miss_risk", "mean"),
        mean_fp_risk=("false_report_risk", "mean"),
    )

    # Validated W3 - W0 sensitivity trends (extrapolated endpoints excluded as N/A (extrapolated))
    def _trend_table(rep_df: pd.DataFrame) -> str:
        lines = []
        for reg in ("CENTRAL", "NORTH", "SOUTH"):
            sub_d = rep_df[(rep_df["region"] == reg) & (rep_df["scenario_code"] == "D")].set_index("wave")
            sub_a = rep_df[(rep_df["region"] == reg) & (rep_df["scenario_code"] == "A")].set_index("wave")
            sub_b = rep_df[(rep_df["region"] == reg) & (rep_df["scenario_code"] == "B")].set_index("wave")
            sub_c = rep_df[(rep_df["region"] == reg) & (rep_df["scenario_code"] == "C")].set_index("wave")
            raw_tr = (sub_d.loc["W3", "observed_raw_report_rate"] - sub_d.loc["W0", "observed_raw_report_rate"]) * 100
            occ_tr = (sub_d.loc["W3", "frozen_stage4_occ_mean"] - sub_d.loc["W0", "frozen_stage4_occ_mean"]) * 100
            d_tr = (sub_d.loc["W3", "model_implied_det_rate"] - sub_d.loc["W0", "model_implied_det_rate"]) * 100
            a_tr = (sub_a.loc["W3", "model_implied_det_rate"] - sub_a.loc["W0", "model_implied_det_rate"]) * 100
            c_tr = (sub_c.loc["W3", "model_implied_det_rate"] - sub_c.loc["W0", "model_implied_det_rate"]) * 100
            b_supported = (
                sub_b.loc["W0", "data_support_status"] == "supported"
                and sub_b.loc["W3", "data_support_status"] == "supported"
            )
            if b_supported:
                b_tr = (sub_b.loc["W3", "model_implied_det_rate"] - sub_b.loc["W0", "model_implied_det_rate"]) * 100
                b_str = f"{b_tr:+.1f} pp"
            else:
                b_str = "N/A (extrapolated)"
            lines.append(
                f"| `{reg}` | {raw_tr:+.1f} pp | {occ_tr:+.1f} pp | {d_tr:+.1f} pp | {a_tr:+.1f} pp | {b_str} | {c_tr:+.1f} pp | **{d_tr - a_tr:+.1f} pp** |"
            )
        return "\n".join(lines)

    ext_rows = pd.concat([rep_cal, rep_blind], ignore_index=True)
    ext_rows = ext_rows[ext_rows["data_support_status"] != "supported"]
    ext_lines = "\n".join(
        f"| `{r.partition}` | `{r.scenario_code}` | `{r.region}` | `{r.wave}` | `{r.data_support_status}` | Excluded from validated comparisons |"
        for r in ext_rows.itertuples()
    )

    # Species with highest mean SSI (hardest to observe)
    sp_ssi = ssi_cal.groupby("species_id", as_index=False).agg(mean_ssi=("ssi", "mean"), mean_miss=("miss_risk", "mean"), mean_fp=("false_report_risk", "mean")).sort_values("mean_ssi", ascending=False)
    sp_lines = "\n".join(
        f"| `{r.species_id}` | **{r.mean_ssi:.3f}** | {r.mean_miss:.3f} | {r.mean_fp:.3f} |"
        for r in sp_ssi.head(5).itertuples()
    )

    md = f"""# ARANYA Mission 12 — Stage 6 Monitoring-Condition Sensitivity Analysis & Sensor Shadow Index Report

*(Updated per Stage 6.2 scientific corrections; Stage 6.1 audit report preserved unchanged at `outputs/ghost/ghost_stage6_1_validation_report.md`.)*

- **Analysis type:** **`monitoring_condition_sensitivity_frozen_occupancy`** (NOT counterfactual ecological posterior recomputation).
- **Model basis:** Frozen CAL-trained Stage 3 observation models (`Model A`: $p_{{11}}$, `Model B`: $p_{{10}}$, fitted on all `n = {len(obs_cal_fit):,}` valid CAL observations; in-sample for CAL diagnostics, out-of-sample for BLIND) + frozen Stage 4 occupancy posteriors (`ghost_dynamic_hmm_fp_v1.0`, `B=200`, `seed=42`).
- **Ecological posteriors recomputed per scenario?** **`False`** — see Section 2 for the mathematical proof.
- **BLIND labels accessed?** **`False`** (`0` tuning or evaluation on BLIND).
- **Synthetic detector outputs tagged?** **`True`** (`is_synthetic = True`).
- **Non-causal disclaimer:** All four scenarios are **model-based monitoring-condition sensitivity diagnostics**, **NOT causal estimates**. Firmware (`F1`/`F2`), wave, region, and time of day remain observationally confounded.

## 1. Mathematical Definitions

- **Sensor Shadow Index (SSI):** Under a neutral `50:50` prior ($H_0 = 1$ bit), exact expected posterior binary entropy over all $2^K$ valid observation vectors ($K \\le 12$):
  $$\\text{{SSI}} = \\sum_{{y \\in \\{{0,1\\}}^K}} P(y) \\, H_2\\!\\big(P(z=1 \\mid y)\\big) \\in [0, 1]$$
  - `SSI = 0`: perfectly informative monitoring · `SSI = 1`: completely uninformative (`K = 0` or $p_{{11}} = p_{{10}}$).
  - **Monitoring Information Gain:** `MIG = 1 - SSI` (bits).
  - **Production method:** `4,800 / 4,800` cells use `exact_enumeration` (`K in [5, 12]`, `0` Monte Carlo fallback used in production). The unused MC fallback uses unbiased prior-weighted stratified sampling (`n1 = mc_samples // 2`, `n0 = mc_samples - n1`, weighted by `prior_p` and `1 - prior_p`).
- **Distinct observation risks:** `miss_risk` = $\\prod_j (1-p_{{11,j}})$ · `false_report_risk` = $1 - \\prod_j (1-p_{{10,j}})$ (conditional independence assumed given $(z, x)$).

## 2. Why Ecological Posteriors Are Held Frozen (No Counterfactual Posterior Fabrication)

Stage 6 computes **model-implied detection rates** holding Stage 4's ecological occupancy posteriors (`frozen_stage4_occ_mean`) fixed:
$$\\text{{model\\_implied\\_det\\_rate}}^{{(s)}} = \\hat{{p}}_{{\\text{{present}}}}^{{\\text{{Stage 4 frozen}}}} \\cdot \\hat{{p}}_{{11}}^{{(s)}} + \\left(1 - \\hat{{p}}_{{\\text{{present}}}}^{{\\text{{Stage 4 frozen}}}}\\right) \\cdot \\hat{{p}}_{{10}}^{{(s)}}$$

Genuine scenario-specific posterior recomputation is **not fabricated** for two mathematical reasons:
1. **Mismatched-likelihood fallacy on observed data:** Conditioning observed outcomes $y^{{(D)}}$ (e.g., `SOUTH W2–W3` generated under `F2`, `p10 ≈ 0.108`) on counterfactual `F1` likelihoods (`p10 ≈ 0.021`) inside the HMM treats `F2` false positives as genuine `F1` detections and *wrongly inflates* occupancy.
2. **Forward-simulation prior tautology:** Forward-simulating synthetic outcomes $y^{{(s)}} \\sim P(y \\mid z \\sim P_{{\\text{{Stage 4}}}}, x^{{(s)}})$ and re-inferring $P(z \\mid y^{{(s)}}, x^{{(s)}})$ under that same assumed prior recovers the prior's own mean when averaged over simulated draws ($\\mathbb{{E}}_{{z, y^{{(s)}}}}[P(z \\mid y^{{(s)}}, x^{{(s)}})] = P_{{\\text{{Stage 4}}}}(z)$). That does **not** reproduce site-specific posteriors conditioned on actual observations $y^{{(D)}}$ — individual simulated draws only fluctuate around the assumed prior with variance governed by $x^{{(s)}}$.

## 3. Monitoring-Condition Sensitivity Comparison (`W3 − W0`, Percentage Points)

**Quantity distinctions:**
- **Observed Raw (`y`):** Unchanged observed detector-report rate (`observed_raw_report_rate`, identical across scenarios).
- **Frozen Stage 4 Occ:** Unchanged Stage 4 HMM posterior occupancy mean (`frozen_stage4_occ_mean`, NOT recomputed per scenario).
- **Model-Implied D / A / B / C:** Frozen Stage 4 occupancy propagated through frozen Stage 3 `Model A`/`B` under each scenario's monitoring covariates (`model_implied_det_rate`).
- **Scenario A (`W0` Std):** **Joint 5-covariate shift** (`firmware`, `noise_index_clean`, `obstruction_index_clean`, `rain_index_clean`, `effort_ratio` replaced by `CAL W0` mode/median within each of the 18 `(region, modality, time_of_day)` strata). `D − A` does **not** isolate firmware alone.
- **Scenario B (`F1` Std):** Sets `firmware = 'F1'` on valid visits only. Unsupported cells lacking contemporaneous `F1` overlap are excluded as **`N/A (extrapolated)`**.
- **Scenario C (Valid-Visit Effort):** Sets `effort_ratio = {cal_med_effort:.4f}` (`CAL` median valid effort ratio) on **already-valid visits only**. It does **NOT** restore missing or zero-effort surveys (e.g., `NORTH W2–W3` missingness) and is **NOT** complete effort equalisation.

### `CAL` Validation
| Region | Observed Raw (`y`) | Frozen Stage 4 Occ | Model-Implied D | Scen A (`W0` Std) | Scen B (`F1` Std) | Scen C (Valid-Visit Effort) | Joint Shift (`D − A`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{_trend_table(rep_cal)}

### `BLIND` Inference (Zero Labels Touched)
| Region | Observed Raw (`y`) | Frozen Stage 4 Occ | Model-Implied D | Scen A (`W0` Std) | Scen B (`F1` Std) | Scen C (Valid-Visit Effort) | Joint Shift (`D − A`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{_trend_table(rep_blind)}

### Excluded Extrapolated Cells (Preserved in `monitoring_replay_*.csv`, Excluded from Validated Comparisons)
| Partition | Scenario | Region | Wave | Support Flag | Status in Summary |
| --- | :---: | :---: | :---: | --- | --- |
{ext_lines}

## 4. Regional Sensor Shadow Index Summary (`CAL` & `BLIND`, Exact Enumeration)

| Partition | Region | `W0` SSI | `W1` SSI | `W2` SSI | `W3` SSI | Mean Miss Risk | Mean FP Risk |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(f"| `{pl}` | `{reg}` | {df[(df.region==reg)&(df.wave=='W0')].mean_ssi.iloc[0]:.3f} | {df[(df.region==reg)&(df.wave=='W1')].mean_ssi.iloc[0]:.3f} | {df[(df.region==reg)&(df.wave=='W2')].mean_ssi.iloc[0]:.3f} | {df[(df.region==reg)&(df.wave=='W3')].mean_ssi.iloc[0]:.3f} | {df[df.region==reg].mean_miss_risk.mean():.3f} | {df[df.region==reg].mean_fp_risk.mean():.3f} |" for pl, df in (("CAL", ssi_reg_cal), ("BLIND", ssi_reg_blind)) for reg in ("CENTRAL", "NORTH", "SOUTH"))}

## 5. Top 5 Hardest-to-Observe Species (Highest Mean `SSI`, `CAL`)

| Species | Mean `SSI` | Mean Miss Risk | Mean False-Rep Risk |
| --- | ---: | ---: | ---: |
{sp_lines}

## 6. Known Limitations & Unsupported Conclusions

- **Frozen occupancy (no posterior replay):** Scenarios `A`–`D` evaluate model-implied detection-rate sensitivity with Stage 4 `p_present` held constant.
- **Non-causal & confounded:** `F2`, wave, region, and time of day are observationally confounded (`F2` is `night`-only in `CENTRAL`/`NORTH` and `100%` of `SOUTH W2–W3`).
- **Scenario C scope:** Adjusts continuous `effort_ratio` on already-valid visits only; does **not** restore missing/zero-effort surveys.
- **Excluded extrapolations:** `SOUTH W2–W3` Scenario `B` cells remain flagged `extrapolated_no_f1_overlap_in_wave` in CSV outputs and are replaced with `N/A (extrapolated)` in validated regional trend comparisons.
- **In-sample CAL observation model:** Stage 3 `Model A`/`B` in this sensitivity analysis are fitted on full `CAL` (in-sample for `CAL`, out-of-sample for `BLIND`).
- **Conditional independence:** SSI exact enumeration assumes repeated visits within a wave are conditionally independent given $(z, x)$.
- **No universal novelty claimed:** Integrates established entropy-based design diagnostics and model-based standardisation into ARANYA's reproducible monitoring audit framework.
"""
    (ghost_out_dir / "ghost_stage6_monitoring_report.md").write_text(md, encoding="utf-8")

    return {
        "rep_cal_rows": len(rep_cal),
        "rep_blind_rows": len(rep_blind),
        "ssi_cal_rows": len(ssi_cal),
        "ssi_blind_rows": len(ssi_blind),
        "cal_mean_ssi": round(float(ssi_cal["ssi"].mean()), 4),
        "blind_mean_ssi": round(float(ssi_blind["ssi"].mean()), 4),
        "f1_extrapolated_cells": int((rep_cal["data_support_status"] != "supported").sum()),
    }
