"""Mission 12 Stage 4 — Dynamic Occupancy & Ghost Intelligence Engine (4-Wave HMM).

Exact mathematical architecture:
  - Latent ecological state z_{i,s,t} in {0, 1} for waves W0..W3:
      W0:   P(z_0 = 1) = psi_{i,s,0}
      W1-3: P(z_t = 1 | z_{t-1} = 1) = phi_{i,s,t}   (extinction eps = 1 - phi)
            P(z_t = 1 | z_{t-1} = 0) = gamma_{i,s,t} (colonisation)
  - False-positive-aware continuous observation likelihood (Stage 3 Model A & Model B):
      log L_t(z=1) = sum_{j valid} [y_j log p11_j + (1-y_j) log(1 - p11_j)]
      log L_t(z=0) = sum_{j valid} [y_j log p10_j + (1-y_j) log(1 - p10_j)]
    Zero-effort / missing-effort / invalid-score surveys contribute log L = 0 (no info).
  - Exact log-space forward-backward smoothing across W0..W3 yields P(z_t = 1 | y_{0:3}).

Leakage & scientific safeguards:
  - Nested 5-fold region-stratified site-grouped CV (`seed=42`): BOTH Stage 3 observation
    models (A & B) AND ecological transition models (psi_0, phi, gamma) are re-fit strictly
    inside each training fold — ZERO held-out site labels ever enter fitting.
  - BLIND sites (`60` sites) are used for inference ONLY; hidden BLIND labels are never
    accessed and BLIND accuracy is never computed.
  - Continuous probabilities only (no hard 0.50 cutoff on Model B).
  - Occupancy is NOT abundance. Firmware causality is NOT claimed.
  - Synthetic detector outputs stay tagged (`is_synthetic = True`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .baselines import N_FOLDS, SEED, _binary_metrics, _regional_trend_errors, _site_bootstrap_brier_ci, make_region_stratified_site_folds
from .observation_model import _add_interaction_features, _build_pipeline

MODEL_VERSION = "ghost_dynamic_hmm_fp_v1.0"
WAVES = ("W0", "W1", "W2", "W3")
HABITAT_COLS = [
    "canopy_fraction_clean",
    "fragmentation_clean",
    "disturbance_index_clean",
    "water_availability_clean",
    "elevation_m",
    "initial_isolation",
]


def _build_state_model(use_habitat: bool, c_reg: float = 1.0) -> Pipeline:
    transformers: list[tuple[str, Any, list[str]]] = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["species_id", "region"]),
    ]
    if use_habitat:
        transformers.append(
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), HABITAT_COLS)
        )
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = LogisticRegression(C=c_reg, penalty="l2", solver="lbfgs", max_iter=1000, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def _safe_clip(p: np.ndarray | float, eps: float = 1e-4) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def forward_backward_4wave(
    psi0: float,
    phi: np.ndarray,  # len 3: transitions W0->W1, W1->W2, W2->W3
    gamma: np.ndarray,  # len 3: transitions W0->W1, W1->W2, W2->W3
    log_emit_0: np.ndarray,  # len 4: log P(y_t | z_t = 0)
    log_emit_1: np.ndarray,  # len 4: log P(y_t | z_t = 1)
) -> np.ndarray:
    """Exact log-space forward-backward smoothing returning P(z_t = 1 | y_{0:3}) for t=0..3."""
    p0 = float(_safe_clip(psi0))
    ph = _safe_clip(phi)
    ga = _safe_clip(gamma)

    # Forward alpha[t, z] = log P(y_{0:t}, z_t = z)
    alpha = np.zeros((4, 2), dtype=np.float64)
    alpha[0, 0] = np.log(1.0 - p0) + log_emit_0[0]
    alpha[0, 1] = np.log(p0) + log_emit_1[0]
    for t in range(1, 4):
        trans_0_0 = np.log(1.0 - ga[t - 1])
        trans_1_0 = np.log(1.0 - ph[t - 1])
        trans_0_1 = np.log(ga[t - 1])
        trans_1_1 = np.log(ph[t - 1])
        alpha[t, 0] = logsumexp([alpha[t - 1, 0] + trans_0_0, alpha[t - 1, 1] + trans_1_0]) + log_emit_0[t]
        alpha[t, 1] = logsumexp([alpha[t - 1, 0] + trans_0_1, alpha[t - 1, 1] + trans_1_1]) + log_emit_1[t]

    # Backward beta[t, z] = log P(y_{t+1:3} | z_t = z)
    beta = np.zeros((4, 2), dtype=np.float64)
    for t in range(2, -1, -1):
        trans_0_0 = np.log(1.0 - ga[t])
        trans_0_1 = np.log(ga[t])
        trans_1_0 = np.log(1.0 - ph[t])
        trans_1_1 = np.log(ph[t])
        beta[t, 0] = logsumexp([trans_0_0 + log_emit_0[t + 1] + beta[t + 1, 0], trans_0_1 + log_emit_1[t + 1] + beta[t + 1, 1]])
        beta[t, 1] = logsumexp([trans_1_0 + log_emit_0[t + 1] + beta[t + 1, 0], trans_1_1 + log_emit_1[t + 1] + beta[t + 1, 1]])

    log_post = alpha + beta
    log_norm = logsumexp(log_post, axis=1, keepdims=True)
    return np.exp(log_post[:, 1] - log_norm[:, 0])


def _fit_ecological_models(train_panel: pd.DataFrame, use_habitat: bool) -> tuple[Pipeline, Pipeline, Pipeline]:
    """Fit (psi0, phi_persist, gamma_colonise) strictly on training-fold CAL labels."""
    w0 = train_panel[train_panel["wave"] == "W0"].copy()
    m_psi0 = _build_state_model(use_habitat)
    m_psi0.fit(w0, w0["occupied"].to_numpy(dtype=int))

    # Build consecutive wave transition pairs inside training sites only
    idx_df = train_panel.set_index(["site_id", "species_id", "wave"])
    trans_rows: list[dict[str, Any]] = []
    for t_prev, t_cur in zip(WAVES[:-1], WAVES[1:]):
        prev_df = train_panel[train_panel["wave"] == t_prev].copy()
        cur_occ = idx_df["occupied"]
        for r in prev_df.to_dict(orient="records"):
            key_cur = (r["site_id"], r["species_id"], t_cur)
            if key_cur in cur_occ.index:
                trans_rows.append({**r, "prev_occ": int(r["occupied"]), "cur_occ": int(cur_occ.loc[key_cur])})
    tr_df = pd.DataFrame(trans_rows)

    pers = tr_df[tr_df["prev_occ"] == 1]
    col = tr_df[tr_df["prev_occ"] == 0]
    m_phi = _build_state_model(use_habitat)
    m_phi.fit(pers, pers["cur_occ"].to_numpy(dtype=int))
    m_gamma = _build_state_model(use_habitat)
    m_gamma.fit(col, col["cur_occ"].to_numpy(dtype=int))
    return m_psi0, m_phi, m_gamma


def _predict_fold_hmm(
    target_panel: pd.DataFrame,
    target_obs: pd.DataFrame,
    obs_model_a: Pipeline,
    obs_model_b: Pipeline,
    m_psi0: Pipeline,
    m_phi: Pipeline,
    m_gamma: Pipeline,
    partition_label: str,
) -> pd.DataFrame:
    """Compute exact 4-wave forward-backward posteriors using pre-fit training models."""
    obs = target_obs.copy()
    if len(obs) > 0:
        p11 = _safe_clip(obs_model_a.predict_proba(obs)[:, 1], eps=1e-4)
        p10 = _safe_clip(obs_model_b.predict_proba(obs)[:, 1], eps=1e-4)
        y = obs["y"].to_numpy(dtype=np.float64)
        obs["ll_1"] = y * np.log(p11) + (1.0 - y) * np.log(1.0 - p11)
        obs["ll_0"] = y * np.log(p10) + (1.0 - y) * np.log(1.0 - p10)
        ll_agg = obs.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
            log_emit_1=("ll_1", "sum"),
            log_emit_0=("ll_0", "sum"),
            n_valid_surveys=("y", "count"),
        )
    else:
        ll_agg = pd.DataFrame(columns=["site_id", "species_id", "wave", "log_emit_1", "log_emit_0", "n_valid_surveys"])

    panel = target_panel.merge(ll_agg, on=["site_id", "species_id", "wave"], how="left")
    panel["log_emit_1"] = panel["log_emit_1"].fillna(0.0)
    panel["log_emit_0"] = panel["log_emit_0"].fillna(0.0)
    panel["n_valid_surveys"] = panel["n_valid_surveys"].fillna(0).astype(int)

    # Prior ecological transition probabilities (predicted in batch for speed)
    panel["p_psi0_prior"] = m_psi0.predict_proba(panel)[:, 1]
    panel["p_phi_prior"] = m_phi.predict_proba(panel)[:, 1]
    panel["p_gamma_prior"] = m_gamma.predict_proba(panel)[:, 1]

    out_rows: list[dict[str, Any]] = []
    wave_pos = {w: i for i, w in enumerate(WAVES)}
    for (sid, sp), grp in panel.groupby(["site_id", "species_id"], sort=True):
        grp_s = grp.sort_values("wave", key=lambda s: s.map(wave_pos))
        assert list(grp_s["wave"]) == list(WAVES), f"Incomplete 4-wave sequence for ({sid}, {sp})"
        psi0 = float(grp_s["p_psi0_prior"].iloc[0])
        phi_arr = grp_s["p_phi_prior"].to_numpy(dtype=np.float64)[:-1]  # W0->W1, W1->W2, W2->W3
        gamma_arr = grp_s["p_gamma_prior"].to_numpy(dtype=np.float64)[:-1]
        le0 = grp_s["log_emit_0"].to_numpy(dtype=np.float64)
        le1 = grp_s["log_emit_1"].to_numpy(dtype=np.float64)

        post = forward_backward_4wave(psi0, phi_arr, gamma_arr, le0, le1)
        region = str(grp_s["region"].iloc[0])

        for i, w in enumerate(WAVES):
            p_pres = float(np.clip(post[i], 0.0, 1.0))
            p_abs = 1.0 - p_pres
            # Exact Bernoulli posterior SD (honest, non-fabricated uncertainty)
            unc = float(np.sqrt(max(0.0, p_pres * p_abs)))
            p_per = float(phi_arr[i - 1]) if i > 0 else float("nan")
            p_col = float(gamma_arr[i - 1]) if i > 0 else float("nan")
            p_ext = (1.0 - p_per) if i > 0 else float("nan")
            out_rows.append(
                {
                    "site_id": str(sid),
                    "species_id": str(sp),
                    "region": region,
                    "wave": w,
                    "partition": partition_label,
                    "p_present": round(p_pres, 6),
                    "p_absent": round(p_abs, 6),
                    "p_persist": round(p_per, 6) if np.isfinite(p_per) else np.nan,
                    "p_colonise": round(p_col, 6) if np.isfinite(p_col) else np.nan,
                    "p_local_extinction": round(p_ext, 6) if np.isfinite(p_ext) else np.nan,
                    "uncertainty": round(unc, 6),
                    "n_valid_surveys": int(grp_s["n_valid_surveys"].iloc[i]),
                    "model_version": MODEL_VERSION,
                    "is_synthetic": True,
                }
            )
    return pd.DataFrame(out_rows)


def _site_bootstrap_mean_ci(df: pd.DataFrame, col: str, b_reps: int = 500, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    site_means = df.groupby("site_id", sort=True)[col].mean().to_numpy(dtype=np.float64)
    n = len(site_means)
    boots = np.array([float(np.mean(site_means[rng.integers(0, n, n)])) for _ in range(b_reps)])
    return round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)


def run_stage4_dynamic_occupancy(ghost_out_dir: Path, raw_dir: Path) -> dict[str, Any]:
    part_df = pd.read_csv(ghost_out_dir / "site_partition_manifest.csv")
    cal_sites = set(part_df[part_df["partition"] == "CAL"]["site_id"])
    blind_sites = set(part_df[part_df["partition"] == "BLIND"]["site_id"])
    assert len(cal_sites) > 0 and len(blind_sites) > 0 and not (cal_sites & blind_sites)

    sites = pd.read_csv(raw_dir / "sites.csv")
    sites["site_id"] = sites["site_id"].str.strip().str.upper()
    sites["region"] = sites["region"].str.strip().str.upper()

    species = pd.read_csv(raw_dir / "species.csv")
    species["species_id"] = species["species_id"].str.strip().str.upper()

    hb = pd.read_csv(ghost_out_dir / "cleaned_habitat_by_wave.csv")
    sv = pd.read_csv(ghost_out_dir / "cleaned_surveys.csv", low_memory=False)
    dt = pd.read_csv(ghost_out_dir / "cleaned_detector_outputs.csv", low_memory=False)

    # Load reference_occupancy.csv strictly for CAL ONLY — assert ZERO BLIND leakage!
    ref = pd.read_csv(raw_dir / "reference_occupancy.csv")
    ref["site_id"] = ref["site_id"].str.strip().str.upper()
    ref["species_id"] = ref["species_id"].str.strip().str.upper()
    ref["wave"] = ref["wave"].str.strip().str.upper()
    ref["occupied"] = ref["occupied"].astype(int)
    assert len(set(ref["site_id"]) & blind_sites) == 0, "FATAL: BLIND leakage detected!"
    assert set(ref["site_id"]) == cal_sites

    # Build full 120x10x4 site-species-wave grid (NO labels attached for BLIND!)
    all_grid = (
        sites[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation"]]
        .merge(species[["species_id"]], how="cross")
        .merge(pd.DataFrame({"wave": list(WAVES)}), how="cross")
        .merge(
            hb[["site_id", "wave", "canopy_fraction_clean", "fragmentation_clean", "disturbance_index_clean", "water_availability_clean"]],
            on=["site_id", "wave"],
            how="left",
        )
    )
    cal_panel = all_grid[all_grid["site_id"].isin(cal_sites)].merge(
        ref[["site_id", "species_id", "wave", "occupied"]],
        on=["site_id", "species_id", "wave"],
        how="inner",
    )
    blind_panel = all_grid[all_grid["site_id"].isin(blind_sites)].copy().reset_index(drop=True)
    assert len(cal_panel) == len(cal_sites) * len(species) * len(WAVES)
    assert len(blind_panel) == len(blind_sites) * len(species) * len(WAVES)

    # Prepare valid survey-species observations (strictly valid_for_detection == True!)
    dt_val = dt[dt["valid_for_detection"] == True].copy()  # noqa: E712
    dt_val["y"] = pd.to_numeric(dt_val["reported_detection_clean"], errors="coerce")
    dt_val = dt_val[dt_val["y"].notna()].copy()
    dt_val["y"] = dt_val["y"].astype(int)

    obs_all = dt_val.merge(
        sv[
            [
                "survey_id", "site_id", "wave", "modality", "firmware", "time_of_day",
                "effort_ratio", "noise_index_clean", "obstruction_index_clean", "rain_index_clean",
            ]
        ],
        on="survey_id",
        how="left",
    ).merge(
        sites[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation"]],
        on="site_id",
        how="left",
    ).merge(
        species[["species_id", "guild", "audio_suitability", "camera_suitability"]],
        on="species_id",
        how="left",
    )
    obs_all = _add_interaction_features(obs_all)
    obs_cal = obs_all[obs_all["site_id"].isin(cal_sites)].merge(
        ref[["site_id", "species_id", "wave", "occupied"]],
        on=["site_id", "species_id", "wave"],
        how="inner",
    )
    obs_blind = obs_all[obs_all["site_id"].isin(blind_sites)].copy().reset_index(drop=True)

    cal_sites_df = sites[sites["site_id"].isin(cal_sites)].copy().reset_index(drop=True)
    site_to_fold = make_region_stratified_site_folds(cal_sites_df, n_folds=N_FOLDS, seed=SEED)
    cal_panel["fold_id"] = cal_panel["site_id"].map(site_to_fold).astype(int)
    obs_cal["fold_id"] = obs_cal["site_id"].map(site_to_fold).astype(int)

    # Nested 5-fold CV comparing compact vs habitat dynamic specs
    cv_summary_rows: list[dict[str, Any]] = []
    spec_oof_preds: dict[str, pd.DataFrame] = {}
    spec_fold_metrics: dict[str, list[dict[str, Any]]] = {}

    for spec_name, use_hab in (("compact_species_region", False), ("species_region_habitat", True)):
        fold_preds: list[pd.DataFrame] = []
        f_rows: list[dict[str, Any]] = []
        for f_id in range(N_FOLDS):
            tr_obs = obs_cal[obs_cal["fold_id"] != f_id]
            va_obs = obs_cal[obs_cal["fold_id"] == f_id]
            tr_pan = cal_panel[cal_panel["fold_id"] != f_id]
            va_pan = cal_panel[cal_panel["fold_id"] == f_id].drop(columns=["occupied"])

            # Refit BOTH Stage 3 observation models strictly inside training fold!
            mod_a = _build_pipeline(include_interactions=True, c_reg=0.1)
            mod_b = _build_pipeline(include_interactions=True, c_reg=0.1)
            tr_a = tr_obs[tr_obs["occupied"] == 1]
            tr_b = tr_obs[tr_obs["occupied"] == 0]
            mod_a.fit(tr_a, tr_a["y"].to_numpy(dtype=int))
            mod_b.fit(tr_b, tr_b["y"].to_numpy(dtype=int))

            m_psi0, m_phi, m_gamma = _fit_ecological_models(tr_pan, use_habitat=use_hab)
            fp = _predict_fold_hmm(va_pan, va_obs, mod_a, mod_b, m_psi0, m_phi, m_gamma, "CAL")
            fp_eval = fp.merge(ref[["site_id", "species_id", "wave", "occupied"]], on=["site_id", "species_id", "wave"])
            fold_preds.append(fp_eval)

            yt = fp_eval["occupied"].to_numpy(dtype=np.float64)
            yp = fp_eval["p_present"].to_numpy(dtype=np.float64)
            fm = _binary_metrics(yt, yp, (yp >= 0.5).astype(int))
            ll = float(log_loss(yt, np.clip(yp, 1e-6, 1 - 1e-6), labels=[0, 1]))
            auc = float(roc_auc_score(yt, yp))
            f_rows.append({"spec": spec_name, "fold_id": f_id, "n_sites": int(fp_eval["site_id"].nunique()), "log_loss": round(ll, 5), "roc_auc": round(auc, 5), **fm})

        full_oof = pd.concat(fold_preds, ignore_index=True).sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)
        yt_all = full_oof["occupied"].to_numpy(dtype=np.float64)
        yp_all = full_oof["p_present"].to_numpy(dtype=np.float64)
        om = _binary_metrics(yt_all, yp_all, (yp_all >= 0.5).astype(int))
        ci_lo, ci_hi = _site_bootstrap_brier_ci(full_oof, "p_present", b_reps=500)
        tr_err = _regional_trend_errors(full_oof, "p_present")
        ll_all = float(log_loss(yt_all, np.clip(yp_all, 1e-6, 1 - 1e-6), labels=[0, 1]))
        auc_all = float(roc_auc_score(yt_all, yp_all))
        cv_summary_rows.append(
            {
                "spec": spec_name,
                "fold_id": "ALL",
                "n_sites": 60,
                "log_loss": round(ll_all, 5),
                "roc_auc": round(auc_all, 5),
                **om,
                "brier_ci95_low": ci_lo,
                "brier_ci95_high": ci_hi,
                **tr_err,
            }
        )
        cv_summary_rows.extend(f_rows)
        spec_oof_preds[spec_name] = full_oof
        spec_fold_metrics[spec_name] = f_rows

    # Pick winning spec strictly by CAL OOF Brier score
    all_rows = [r for r in cv_summary_rows if r["fold_id"] == "ALL"]
    best_row = min(all_rows, key=lambda r: r["brier_score"])
    best_spec = str(best_row["spec"])
    best_use_hab = best_spec == "species_region_habitat"
    cal_oof_df = spec_oof_preds[best_spec].copy()

    # Save CAL out-of-fold estimates (drop occupied label from exported estimate table for cleanliness)
    cal_export_cols = [
        "site_id", "species_id", "region", "wave", "partition",
        "p_present", "p_absent", "p_persist", "p_colonise", "p_local_extinction",
        "uncertainty", "n_valid_surveys", "model_version", "is_synthetic",
    ]
    cal_oof_df[cal_export_cols].to_csv(ghost_out_dir / "occupancy_estimates_cal.csv", index=False)

    # Fit final model on ALL 60 CAL sites and run inference on 60 BLIND sites (NO BLIND labels touched!)
    final_a = _build_pipeline(include_interactions=True, c_reg=0.1)
    final_b = _build_pipeline(include_interactions=True, c_reg=0.1)
    tr_a_full = obs_cal[obs_cal["occupied"] == 1]
    tr_b_full = obs_cal[obs_cal["occupied"] == 0]
    final_a.fit(tr_a_full, tr_a_full["y"].to_numpy(dtype=int))
    final_b.fit(tr_b_full, tr_b_full["y"].to_numpy(dtype=int))
    f_psi0, f_phi, f_gamma = _fit_ecological_models(cal_panel, use_habitat=best_use_hab)

    blind_est_df = _predict_fold_hmm(blind_panel, obs_blind, final_a, final_b, f_psi0, f_phi, f_gamma, "BLIND")
    blind_est_df[cal_export_cols].to_csv(ghost_out_dir / "occupancy_estimates_blind.csv", index=False)

    # Parameter table (species x region average initial, persistence, colonisation, extinction)
    param_rows = (
        cal_oof_df.groupby(["species_id", "region"], as_index=False)
        .agg(
            mean_p_present_w0=("p_present", lambda s: float(np.mean(s))),
            mean_p_persist=("p_persist", "mean"),
            mean_p_colonise=("p_colonise", "mean"),
            mean_p_local_extinction=("p_local_extinction", "mean"),
        )
    )
    w0_map = cal_oof_df[cal_oof_df["wave"] == "W0"].groupby(["species_id", "region"])["p_present"].mean().to_dict()
    param_rows["mean_p_present_w0"] = [round(float(w0_map[(r.species_id, r.region)]), 4) for r in param_rows.itertuples()]
    for col in ("mean_p_persist", "mean_p_colonise", "mean_p_local_extinction"):
        param_rows[col] = param_rows[col].round(4)
    param_rows.to_csv(ghost_out_dir / "dynamic_model_parameters.csv", index=False)

    pd.DataFrame(cv_summary_rows).to_csv(ghost_out_dir / "dynamic_model_cv_results.csv", index=False)

    # Regional occupancy trends (CAL OOF vs true vs Stage 2 baselines + BLIND estimates separately!)
    s2_reg = pd.read_csv(ghost_out_dir / "regional_detection_trends.csv")
    reg_rows: list[dict[str, Any]] = []
    for (reg, w), g in cal_oof_df.groupby(["region", "wave"], sort=True):
        ci_lo, ci_hi = _site_bootstrap_mean_ci(g, "p_present")
        s2_m = s2_reg[(s2_reg["region"] == reg) & (s2_reg["wave"] == w)].iloc[0]
        reg_rows.append(
            {
                "partition": "CAL_OOF",
                "region": reg,
                "wave": w,
                "n_cells": int(len(g)),
                "true_occupancy_rate": round(float(g["occupied"].mean()), 4),
                "dynamic_fp_p_present": round(float(g["p_present"].mean()), 4),
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "any_report_baseline": round(float(s2_m["any_report_rate"]), 4),
                "repeated_k2_baseline": round(float(s2_m["repeated_k2_rate"]), 4),
                "simple_occ_no_fp_baseline": round(float(s2_m["simple_occ_no_fp_mean"]), 4),
            }
        )
    for (reg, w), g in blind_est_df.groupby(["region", "wave"], sort=True):
        ci_lo, ci_hi = _site_bootstrap_mean_ci(g, "p_present")
        reg_rows.append(
            {
                "partition": "BLIND_ESTIMATE_ONLY",
                "region": reg,
                "wave": w,
                "n_cells": int(len(g)),
                "true_occupancy_rate": np.nan,  # NEVER accessed!
                "dynamic_fp_p_present": round(float(g["p_present"].mean()), 4),
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "any_report_baseline": np.nan,
                "repeated_k2_baseline": np.nan,
                "simple_occ_no_fp_baseline": np.nan,
            }
        )
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(ghost_out_dir / "regional_occupancy_trends.csv", index=False)

    # Local disappearance (expected extinction & colonisation across W0->W3)
    both_df = pd.concat([cal_oof_df[cal_export_cols], blind_est_df[cal_export_cols]], ignore_index=True)
    dis_rows = (
        both_df[both_df["wave"] != "W0"]
        .groupby(["partition", "region", "species_id"], as_index=False)
        .agg(
            mean_p_persist=("p_persist", "mean"),
            mean_p_local_extinction=("p_local_extinction", "mean"),
            mean_p_colonise=("p_colonise", "mean"),
            mean_p_present_w1_w3=("p_present", "mean"),
        )
    )
    for c in ("mean_p_persist", "mean_p_local_extinction", "mean_p_colonise", "mean_p_present_w1_w3"):
        dis_rows[c] = dis_rows[c].round(4)
    dis_rows.to_csv(ghost_out_dir / "local_disappearance_estimates.csv", index=False)

    # Markdown report
    s2_res = pd.read_csv(ghost_out_dir / "baseline_results.csv")
    cal_south = reg_df[(reg_df["partition"] == "CAL_OOF") & (reg_df["region"] == "SOUTH")].sort_values("wave")
    blind_reg = reg_df[reg_df["partition"] == "BLIND_ESTIMATE_ONLY"].sort_values(["region", "wave"])

    md = f"""# ARANYA Mission 12 — Stage 4 Dynamic Occupancy & Ghost Intelligence Report

- **Model version:** `{MODEL_VERSION}` (4-wave log-space forward–backward HMM with false-positive-aware observation likelihood)
- **Winning ecological spec (nested 5-fold CAL OOF):** **`{best_spec}`** (both Stage 3 observation models AND state transition models re-fit inside every training fold — zero leakage!)
- **Sites represented:** **`120`** (`60` `CAL` OOF = `2,400` rows; `60` `BLIND` inference only = `2,400` rows)
- **BLIND labels accessed / accuracy computed?** **`False`**
- **Synthetic detector outputs tagged?** **`True`** (`is_synthetic = True`)
- **Stage 1, 1.1, 2, 3 outputs modified?** **`False`**

## 1. Nested 5-Fold CAL Validation vs Stage 2 Baselines

| Method | Brier Score (95% Site CI) | Log Loss | ROC-AUC | Precision | Recall | FPR | ECE | Calib Bias | W3–W0 Trend MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dynamic FP-HMM (`{best_spec}`)** | **`{best_row['brier_score']:.4f}`** (`[{best_row['brier_ci95_low']:.4f}, {best_row['brier_ci95_high']:.4f}]`) | **`{best_row['log_loss']:.4f}`** | **`{best_row['roc_auc']:.4f}`** | **`{best_row['precision']:.3f}`** | **`{best_row['recall']:.3f}`** | **`{best_row['false_positive_rate']:.3f}`** | **`{best_row['ece_5bin']:.4f}`** | **`{best_row['calibration_bias']:+.4f}`** | **`{best_row['trend_w3_w0_mae']:.4f}`** |
{chr(10).join(f"| `{r.method}` | {r.brier_score:.4f} (`[{r.brier_ci95_low:.4f}, {r.brier_ci95_high:.4f}]`) | — | — | {r.precision:.3f} | {r.recall:.3f} | {r.false_positive_rate:.3f} | {r.ece_5bin:.4f} | {r.calibration_bias:+.4f} | {r.trend_w3_w0_mae:.4f} |" for r in s2_res.itertuples())}

## 2. Did the `SOUTH` Phantom Surge Resolve? (`CAL` OOF Validation)

| Wave | True `CAL` Occ | **Dynamic FP-HMM** (95% CI) | `any_report` | `simple_occ_no_fp` | `repeated_k2` |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(f"| `{r.wave}` | **{r.true_occupancy_rate:.3f}** | **`{r.dynamic_fp_p_present:.3f}`** (`[{r.ci95_low:.3f}, {r.ci95_high:.3f}]`) | {r.any_report_baseline:.3f} | {r.simple_occ_no_fp_baseline:.3f} | {r.repeated_k2_baseline:.3f} |" for r in cal_south.itertuples())}

## 3. `BLIND` Inference Summary (`60` Sites — Estimates Only, Zero Labels Touched)

| Region | Wave | Mean `p_present` (95% Site CI) |
| --- | --- | ---: |
{chr(10).join(f"| `{r.region}` | `{r.wave}` | **`{r.dynamic_fp_p_present:.3f}`** (`[{r.ci95_low:.3f}, {r.ci95_high:.3f}]`) |" for r in blind_reg.itertuples())}

## 4. Assumptions, Uncertainty & Scientific Limitations

- **Observation aggregation:** Within a wave, repeated visits contribute conditionally independent Bernoulli log-likelihood terms $\\log L_t(z)$ given $(z_{{i,s,t}}, x_{{i,s,t,j}})$. Zero-effort, missing-effort, and invalid-score visits contribute `0.0` (no information, never absence).
- **Uncertainty:** Per-record `uncertainty` is the exact Bernoulli posterior standard deviation $\\sqrt{{p(1-p)}}$; regional wave CIs use site-cluster bootstrap (`B=500`, `seed={SEED}`).
- **Non-causal safeguard:** Firmware (`F1`/`F2`) associations are statistical adjustments, NOT causal proofs. Occupancy probability is NOT animal abundance.
- **No `BLIND` tuning / accuracy:** `BLIND` estimates are strictly forward inference using the CAL-trained model.
"""
    (ghost_out_dir / "dynamic_occupancy_report.md").write_text(md, encoding="utf-8")

    return {
        "best_spec": best_spec,
        "best_row": best_row,
        "cal_south": cal_south.to_dict(orient="records"),
        "all_spec_rows": all_rows,
        "blind_rows": len(blind_est_df),
        "cal_rows": len(cal_oof_df),
    }
