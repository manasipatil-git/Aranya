"""Mission 12 Stage 2 — Detection Baselines, 5-Fold Region-Stratified Site-Grouped CV & Monitoring Analysis.

Scientific safeguards:
- Uses ONLY the 60 CAL sites from `site_partition_manifest.csv` (`reference_occupancy.csv`
  asserted strictly disjoint from BLIND sites).
- Zero-effort, missing-effort, negative-effort, excessive-duration, missing-score, and
  error-coded rows are NEVER treated as valid detections or absences.
- Cells with 0 valid surveys remain explicitly `insufficient_evidence` (NaN), not absence.
- All detector outputs remain explicitly tagged `is_synthetic_detector_output = True`.
- Occupancy is NOT abundance; firmware differences are observational, NOT causal claims.
- Never modifies Stage 1 outputs or Mission 02 code/outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
N_FOLDS = 5
BOOTSTRAP_B = 1000


def make_region_stratified_site_folds(
    cal_sites_df: pd.DataFrame,
    n_folds: int = N_FOLDS,
    seed: int = SEED,
) -> dict[str, int]:
    """Assign each CAL site to exactly one fold, stratified by region."""
    rng = np.random.default_rng(seed)
    site_to_fold: dict[str, int] = {}
    for _, grp in cal_sites_df.sort_values("site_id").groupby("region", sort=True):
        sids = grp["site_id"].tolist()
        perm = rng.permutation(len(sids))
        for rank, idx in enumerate(perm):
            site_to_fold[str(sids[int(idx)])] = int(rank % n_folds)
    return site_to_fold


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    brier = float(np.mean((y_prob - y_true) ** 2))
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    mean_pred = float(np.mean(y_prob))
    mean_true = float(np.mean(y_true))

    # 5-bin Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, 6)
    ece = 0.0
    n = len(y_true)
    for b in range(5):
        if b < 4:
            m = (y_prob >= bins[b]) & (y_prob < bins[b + 1])
        else:
            m = (y_prob >= bins[b]) & (y_prob <= bins[b + 1])
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(y_prob[m])) - float(np.mean(y_true[m])))
    return {
        "n_eval": int(n),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "brier_score": round(brier, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "false_positive_rate": round(fpr, 5),
        "ece_5bin": round(float(ece), 5),
        "mean_predicted_prob": round(mean_pred, 5),
        "mean_true_occupancy": round(mean_true, 5),
        "calibration_bias": round(mean_pred - mean_true, 5),
    }


def _site_bootstrap_brier_ci(
    df_eval: pd.DataFrame,
    prob_col: str,
    b_reps: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> tuple[float, float]:
    """Site-cluster bootstrap 95% CI for Brier score (preserves within-site correlation)."""
    rng = np.random.default_rng(seed)
    groups = [
        (g["occupied"].to_numpy(dtype=np.float64), g[prob_col].to_numpy(dtype=np.float64))
        for _, g in df_eval.groupby("site_id", sort=True)
    ]
    n_sites = len(groups)
    site_sq_sum = np.array([float(np.sum((p - y) ** 2)) for y, p in groups], dtype=np.float64)
    site_n = np.array([len(y) for y, _ in groups], dtype=np.float64)
    vals = np.empty(b_reps, dtype=np.float64)
    for b in range(b_reps):
        idx = rng.integers(0, n_sites, size=n_sites)
        vals[b] = float(np.sum(site_sq_sum[idx]) / max(1.0, np.sum(site_n[idx])))
    return round(float(np.quantile(vals, 0.025)), 5), round(float(np.quantile(vals, 0.975)), 5)


def _regional_trend_errors(df_eval: pd.DataFrame, prob_col: str) -> dict[str, float]:
    """Error in W3 - W0 occupancy change across all (region, species) pairs."""
    grp = df_eval.groupby(["region", "species_id", "wave"], as_index=False).agg(
        true_occ=("occupied", "mean"),
        pred_occ=(prob_col, "mean"),
    )
    w0 = grp[grp["wave"] == "W0"].set_index(["region", "species_id"])
    w3 = grp[grp["wave"] == "W3"].set_index(["region", "species_id"])
    common = w0.index.intersection(w3.index)
    true_delta = w3.loc[common, "true_occ"] - w0.loc[common, "true_occ"]
    pred_delta = w3.loc[common, "pred_occ"] - w0.loc[common, "pred_occ"]
    err = (pred_delta - true_delta).to_numpy(dtype=np.float64)
    return {
        "trend_w3_w0_mae": round(float(np.mean(np.abs(err))), 5),
        "trend_w3_w0_rmse": round(float(np.sqrt(np.mean(err ** 2))), 5),
        "trend_w3_w0_true_mean": round(float(np.mean(true_delta)), 5),
        "trend_w3_w0_pred_mean": round(float(np.mean(pred_delta)), 5),
    }


def _fit_simple_occ_no_fp(train_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Fit per-species (psi, p_det) on train-fold CAL sites assuming FALSE-POSITIVE RATE = 0."""
    params: dict[str, tuple[float, float]] = {}
    for sp, grp in train_df.groupby("species_id", sort=True):
        psi = float(np.clip(grp["occupied"].mean(), 0.001, 0.999))
        pres = grp[grp["occupied"] == 1]
        k_sum = float(pres["n_valid"].sum())
        if k_sum > 0:
            p_det = float(np.clip(pres["n_pos"].sum() / k_sum, 0.001, 0.999))
        else:
            p_det = 0.5
        params[str(sp)] = (psi, p_det)
    return params


def _predict_simple_occ_no_fp(row_sp: str, n_pos: int, n_valid: int, params: dict[str, tuple[float, float]]) -> float:
    """No-FP MacKenzie posterior P(z=1 | data): ANY single report locks P(z=1) = 1.0!"""
    if n_valid <= 0:
        return float("nan")
    if n_pos >= 1:
        return 1.0
    psi, p_det = params.get(row_sp, (0.5, 0.5))
    num = psi * ((1.0 - p_det) ** n_valid)
    den = num + (1.0 - psi)
    return float(num / max(den, 1e-12))


def run_stage2_baselines(ghost_out_dir: Path, raw_dir: Path) -> dict[str, Any]:
    """Execute Stage 2 baselines, 5-fold CV, and monitoring analysis (CAL sites ONLY!)."""
    part_df = pd.read_csv(ghost_out_dir / "site_partition_manifest.csv")
    cal_sites = set(part_df[part_df["partition"] == "CAL"]["site_id"].astype(str))
    blind_sites = set(part_df[part_df["partition"] == "BLIND"]["site_id"].astype(str))
    assert len(cal_sites) == 60 and len(blind_sites) == 60 and not (cal_sites & blind_sites)

    sites_df = pd.read_csv(raw_dir / "sites.csv")
    sites_df["site_id"] = sites_df["site_id"].str.strip().str.upper()
    sites_df["region"] = sites_df["region"].str.strip().str.upper()
    cal_sites_df = sites_df[sites_df["site_id"].isin(cal_sites)].copy().reset_index(drop=True)

    # Load reference_occupancy.csv and IMMEDIATELY verify ZERO BLIND sites exist!
    ref_df = pd.read_csv(raw_dir / "reference_occupancy.csv")
    ref_df["site_id"] = ref_df["site_id"].str.strip().str.upper()
    ref_df["species_id"] = ref_df["species_id"].str.strip().str.upper()
    ref_df["wave"] = ref_df["wave"].str.strip().str.upper()
    ref_df["occupied"] = ref_df["occupied"].astype(int)
    ref_site_set = set(ref_df["site_id"])
    assert len(ref_site_set & blind_sites) == 0, "FATAL: BLIND sites found in reference_occupancy.csv!"
    assert ref_site_set == cal_sites, "Expected reference_occupancy.csv to match exact 60 CAL sites!"

    # Load Stage 1 cleaned surveys & detector outputs (read-only)
    sv = pd.read_csv(ghost_out_dir / "cleaned_surveys.csv", low_memory=False)
    dt = pd.read_csv(ghost_out_dir / "cleaned_detector_outputs.csv", low_memory=False)

    sv_cal = sv[sv["site_id"].isin(cal_sites)].merge(cal_sites_df[["site_id", "region"]], on="site_id", how="left")
    dt_cal = dt[dt["survey_id"].isin(set(sv_cal["survey_id"]))].merge(
        sv_cal[["survey_id", "site_id", "wave", "region", "modality", "firmware", "time_of_day", "active_minutes_clean", "scheduled_minutes_clean"]],
        on="survey_id",
        how="left",
    )

    # Aggregate strictly VALID observations per (site_id, species_id, wave)
    valid_dt = dt_cal[dt_cal["valid_for_detection"] == True].copy()  # noqa: E712
    valid_dt["rep_det_num"] = pd.to_numeric(valid_dt["reported_detection_clean"], errors="coerce")
    valid_dt = valid_dt[valid_dt["rep_det_num"].notna()].copy()

    agg = valid_dt.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        n_valid=("rep_det_num", "count"),
        n_pos=("rep_det_num", "sum"),
        mean_score=("model_score_clean", "mean"),
    )
    agg["n_pos"] = agg["n_pos"].astype(int)
    agg["n_valid"] = agg["n_valid"].astype(int)

    panel = ref_df.merge(cal_sites_df[["site_id", "region"]], on="site_id", how="left").merge(
        agg, on=["site_id", "species_id", "wave"], how="left"
    )
    panel["n_valid"] = panel["n_valid"].fillna(0).astype(int)
    panel["n_pos"] = panel["n_pos"].fillna(0).astype(int)

    # Assign 5 region-stratified site-grouped folds
    site_to_fold = make_region_stratified_site_folds(cal_sites_df, n_folds=N_FOLDS, seed=SEED)
    panel["fold_id"] = panel["site_id"].map(site_to_fold).astype(int)

    # Out-of-fold predictions for Baseline C (no-FP simplified occupancy)
    panel["prob_any_report"] = np.where(panel["n_valid"] > 0, (panel["n_pos"] >= 1).astype(float), np.nan)
    panel["prob_repeated_k2"] = np.where(panel["n_valid"] > 0, (panel["n_pos"] >= 2).astype(float), np.nan)
    panel["prob_repeated_k3"] = np.where(panel["n_valid"] > 0, (panel["n_pos"] >= 3).astype(float), np.nan)
    panel["prob_repeated_k4"] = np.where(panel["n_valid"] > 0, (panel["n_pos"] >= 4).astype(float), np.nan)

    p_occ_oof = np.full(len(panel), np.nan, dtype=np.float64)
    for f_id in range(N_FOLDS):
        tr = panel[panel["fold_id"] != f_id]
        va_idx = panel.index[panel["fold_id"] == f_id]
        params = _fit_simple_occ_no_fp(tr)
        for idx in va_idx:
            r = panel.loc[idx]
            p_occ_oof[idx] = _predict_simple_occ_no_fp(str(r["species_id"]), int(r["n_pos"]), int(r["n_valid"]), params)
    panel["prob_simple_occupancy_no_fp"] = p_occ_oof

    # Evaluate only cells with >= 1 valid survey (zero-valid cells explicitly excluded, NOT absence!)
    n_zero_valid_cells = int((panel["n_valid"] == 0).sum())
    eval_df = panel[panel["n_valid"] > 0].copy().reset_index(drop=True)

    methods = [
        ("baseline_a_any_report", "prob_any_report"),
        ("baseline_b_repeated_k2", "prob_repeated_k2"),
        ("baseline_b_repeated_k3", "prob_repeated_k3"),
        ("baseline_b_repeated_k4", "prob_repeated_k4"),
        ("baseline_c_simple_occupancy_no_fp", "prob_simple_occupancy_no_fp"),
    ]

    summary_rows: list[dict[str, Any]] = []
    cv_rows: list[dict[str, Any]] = []
    for name, col in methods:
        yt = eval_df["occupied"].to_numpy(dtype=np.float64)
        yp = eval_df[col].to_numpy(dtype=np.float64)
        yb = (yp >= 0.5).astype(int)
        m = _binary_metrics(yt, yp, yb)
        ci_lo, ci_hi = _site_bootstrap_brier_ci(eval_df, col)
        tr_err = _regional_trend_errors(eval_df, col)
        summary_rows.append(
            {
                "method": name,
                **m,
                "brier_ci95_low": ci_lo,
                "brier_ci95_high": ci_hi,
                "zero_valid_cells_excluded": n_zero_valid_cells,
                "is_synthetic_detector_output": True,
                **tr_err,
            }
        )
        # Per-fold breakdown (recording fold membership counts!)
        for f_id in range(N_FOLDS):
            sub = eval_df[eval_df["fold_id"] == f_id]
            fm = _binary_metrics(
                sub["occupied"].to_numpy(dtype=np.float64),
                sub[col].to_numpy(dtype=np.float64),
                (sub[col].to_numpy(dtype=np.float64) >= 0.5).astype(int),
            )
            cv_rows.append(
                {
                    "method": name,
                    "fold_id": f_id,
                    "n_sites": int(sub["site_id"].nunique()),
                    "site_ids": ";".join(sorted(sub["site_id"].unique().tolist())),
                    **fm,
                }
            )

    pd.DataFrame(summary_rows).to_csv(ghost_out_dir / "baseline_results.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(ghost_out_dir / "cross_validation_results.csv", index=False)

    # Regional detection trends across W0..W3 (CAL only!)
    reg_trends = (
        eval_df.groupby(["region", "wave"], as_index=False)
        .agg(
            n_cells=("occupied", "count"),
            true_occupancy_rate=("occupied", "mean"),
            any_report_rate=("prob_any_report", "mean"),
            repeated_k2_rate=("prob_repeated_k2", "mean"),
            repeated_k3_rate=("prob_repeated_k3", "mean"),
            simple_occ_no_fp_mean=("prob_simple_occupancy_no_fp", "mean"),
            mean_valid_surveys=("n_valid", "mean"),
            mean_pos_reports=("n_pos", "mean"),
        )
        .sort_values(["region", "wave"])
    )
    reg_trends.to_csv(ghost_out_dir / "regional_detection_trends.csv", index=False)

    # Monitoring effort & confounding analysis (NO causal firmware claims!)
    mon_rows: list[dict[str, Any]] = []
    # Survey-level groupings
    for grp_col in ("wave", "region", "modality", "firmware", "time_of_day"):
        for val, g in sv_cal.groupby(grp_col, sort=True):
            n_tot = len(g)
            n_valid_s = int((g["effort_status"] == "valid").sum())
            n_zero = int((g["effort_status"] == "zero_effort_no_information").sum())
            n_miss = int((g["effort_status"] == "missing_effort_unknown").sum())
            d_sub = dt_cal[dt_cal["survey_id"].isin(set(g["survey_id"]))]
            d_val = d_sub[d_sub["valid_for_detection"] == True]  # noqa: E712
            pos_rate = float(pd.to_numeric(d_val["reported_detection_clean"], errors="coerce").mean()) if len(d_val) else float("nan")
            miss_score_rate = float((d_sub["score_status"] == "missing").mean()) if len(d_sub) else float("nan")
            bad_score_rate = float(d_sub["score_status"].str.startswith("invalid_error_code").mean()) if len(d_sub) else float("nan")
            mon_rows.append(
                {
                    "dimension": grp_col,
                    "category": str(val),
                    "n_surveys": n_tot,
                    "valid_effort_rate": round(n_valid_s / max(1, n_tot), 4),
                    "zero_effort_rate": round(n_zero / max(1, n_tot), 4),
                    "missing_effort_rate": round(n_miss / max(1, n_tot), 4),
                    "mean_active_minutes_valid": round(float(g.loc[g["effort_status"] == "valid", "active_minutes_clean"].mean()), 2),
                    "positive_report_rate_valid": round(pos_rate, 4) if np.isfinite(pos_rate) else None,
                    "missing_score_rate": round(miss_score_rate, 4) if np.isfinite(miss_score_rate) else None,
                    "error_coded_score_rate": round(bad_score_rate, 4) if np.isfinite(bad_score_rate) else None,
                }
            )
    mon_df = pd.DataFrame(mon_rows)
    mon_df.to_csv(ghost_out_dir / "monitoring_effort_analysis.csv", index=False)

    # Markdown report
    res_lines = "\n".join(
        f"| `{r['method']}` | {r['brier_score']:.4f} (`[{r['brier_ci95_low']:.4f}, {r['brier_ci95_high']:.4f}]`) | "
        f"{r['precision']:.3f} | {r['recall']:.3f} | {r['false_positive_rate']:.3f} | {r['ece_5bin']:.4f} | "
        f"{r['calibration_bias']:+.4f} | {r['trend_w3_w0_mae']:.4f} |"
        for r in summary_rows
    )
    mon_lines = "\n".join(
        f"| `{r['dimension']}` | `{r['category']}` | {r['n_surveys']} | {r['valid_effort_rate']:.2%} | "
        f"{r['zero_effort_rate']:.2%} | {r['missing_effort_rate']:.2%} | {r['positive_report_rate_valid']:.3f} | {r['missing_score_rate']:.2%} |"
        for r in mon_rows
    )
    md = f"""# ARANYA Mission 12 — Stage 2 Detection Baselines & Validation Report

- **Partition used:** **`CAL` only (`60` sites, `2,400` site-species-wave cells; `0` BLIND labels accessed)**
- **Cross-validation:** `5`-fold region-stratified, site-grouped (`12` sites/fold = `4` per region, `seed={SEED}`)
- **Cells excluded due to `0` valid usable surveys:** `{n_zero_valid_cells}` *(never treated as absence)*
- **Synthetic detector outputs tagged:** `is_synthetic_detector_output = True`
- **Stage 1 outputs modified?** `False`

## 1. Baseline Comparison (5-Fold Out-of-Fold CAL Performance)

| Method | Brier Score (95% Site Bootstrap CI) | Precision | Recall | FPR | ECE (5-bin) | Calib Bias | W3–W0 Trend MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{res_lines}

## 2. Why Baseline C (No-FP Simplified Occupancy) Fails on Phantom Detections

Baseline C assumes false-positive rate $p_{{10}} = 0$. Therefore, **any single false-positive detector report forces posterior occupancy $\\Pr(z=1 \\mid \\text{{data}}) = 1.0$**, driving high false-positive rates and positive calibration bias ("ghost occupancy"). Stage 3 must explicitly model false positives ($p_{{10}} > 0$) and environmental/firmware/effort covariates.

## 3. Monitoring Effort & Observational Patterns (`CAL` Only — Non-Causal!)

| Dimension | Category | Surveys | Valid effort | Zero effort | Missing effort | Pos. report rate (valid) | Missing score rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{mon_lines}

> **Non-causal safeguard:** Differences across `F1` vs `F2` firmware, modalities, waves, and times of day are observational only — firmware is NOT claimed to *cause* detection changes. Occupancy is NOT animal abundance.
"""
    (ghost_out_dir / "baseline_analysis_report.md").write_text(md, encoding="utf-8")

    return {
        "n_cal_sites": len(cal_sites),
        "n_eval_cells": len(eval_df),
        "n_zero_valid_cells": n_zero_valid_cells,
        "summary_rows": summary_rows,
        "blind_labels_accessed": False,
    }
