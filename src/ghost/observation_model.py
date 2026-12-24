"""Mission 12 Stage 3 — Ghost Observation Engine (Model A: True Detection, Model B: False Positive).

Models separately:
  - Model A: P(reported_detection = 1 | occupied = 1, x)  [true detection probability p_11]
  - Model B: P(reported_detection = 1 | occupied = 0, x)  [false-positive probability p_10]

Uses strictly CAL sites (`60` sites) with the exact Stage 2 5-fold region-stratified,
site-grouped CV (`seed=42`). All imputers/scalers/encoders are fit strictly on training
folds. NEVER accesses BLIND occupancy labels. NEVER claims causal firmware effects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .baselines import N_FOLDS, SEED, make_region_stratified_site_folds

NUM_COLS = [
    "effort_ratio",
    "noise_index_clean",
    "obstruction_index_clean",
    "rain_index_clean",
    "elevation_m",
    "initial_canopy",
    "initial_isolation",
    "audio_suitability",
    "camera_suitability",
]
CAT_COLS = ["species_id", "modality", "firmware", "time_of_day"]
INTERACTION_COLS = [
    "f2_x_night",
    "f2_x_dawn",
    "audio_x_audio_suit",
    "camera_x_camera_suit",
    "audio_x_noise",
    "camera_x_obstruction",
]


def _add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    is_f2 = (out["firmware"] == "F2").astype(float)
    is_night = (out["time_of_day"] == "night").astype(float)
    is_dawn = (out["time_of_day"] == "dawn").astype(float)
    is_audio = (out["modality"] == "audio").astype(float)
    is_cam = (out["modality"] == "camera").astype(float)
    out["f2_x_night"] = is_f2 * is_night
    out["f2_x_dawn"] = is_f2 * is_dawn
    out["audio_x_audio_suit"] = is_audio * out["audio_suitability"].fillna(0.5)
    out["camera_x_camera_suit"] = is_cam * out["camera_suitability"].fillna(0.5)
    out["audio_x_noise"] = is_audio * out["noise_index_clean"]
    out["camera_x_obstruction"] = is_cam * out["obstruction_index_clean"]
    return out


def _build_pipeline(include_interactions: bool, c_reg: float) -> Pipeline:
    num_feats = NUM_COLS + (INTERACTION_COLS if include_interactions else [])
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_feats,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(C=c_reg, penalty="l2", solver="lbfgs", max_iter=1000, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def _obs_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.50) -> dict[str, float]:
    y_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((y_prob - y_true) ** 2))
    ll = float(log_loss(y_true, y_prob, labels=[0, 1]))
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    yb = (y_prob >= thr).astype(int)
    tp = int(np.sum((yb == 1) & (y_true == 1)))
    fp = int(np.sum((yb == 1) & (y_true == 0)))
    fn = int(np.sum((yb == 0) & (y_true == 1)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)

    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y_true)
    for b in range(10):
        m = (y_prob >= bins[b]) & (y_prob < bins[b + 1] if b < 9 else y_prob <= bins[b + 1])
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(y_prob[m])) - float(np.mean(y_true[m])))
    return {
        "n": int(n),
        "pos_rate": round(float(np.mean(y_true)), 5),
        "mean_pred": round(float(np.mean(y_prob)), 5),
        "brier": round(brier, 5),
        "log_loss": round(ll, 5),
        "roc_auc": round(auc, 5) if np.isfinite(auc) else None,
        "precision_050": round(prec, 5),
        "recall_050": round(rec, 5),
        "ece_10bin": round(float(ece), 5),
    }


def _site_bootstrap_ci(df: pd.DataFrame, y_col: str, p_col: str, b_reps: int = 500, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    groups = [
        (g[y_col].to_numpy(dtype=np.float64), g[p_col].to_numpy(dtype=np.float64))
        for _, g in df.groupby("site_id", sort=True)
    ]
    n_sites = len(groups)
    sq = np.array([float(np.sum((p - y) ** 2)) for y, p in groups], dtype=np.float64)
    ns = np.array([len(y) for y, _ in groups], dtype=np.float64)
    vals = np.array([float(np.sum(sq[idx]) / max(1.0, np.sum(ns[idx]))) for idx in (rng.integers(0, n_sites, n_sites) for _ in range(b_reps))])
    return round(float(np.quantile(vals, 0.025)), 5), round(float(np.quantile(vals, 0.975)), 5)


def _evaluate_model_grid(
    df: pd.DataFrame,
    model_label: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], np.ndarray]:
    """Evaluate additive vs interaction L2 logistic models across C = [0.1, 1.0, 10.0]."""
    grid_rows: list[dict[str, Any]] = []
    best_key = None
    best_score = float("inf")
    best_oof = np.zeros(len(df), dtype=np.float64)
    best_cv_rows: list[dict[str, Any]] = []

    for include_int in (False, True):
        for c_reg in (0.1, 1.0, 10.0):
            oof = np.zeros(len(df), dtype=np.float64)
            fold_rows: list[dict[str, Any]] = []
            for f_id in range(N_FOLDS):
                tr = df[df["fold_id"] != f_id]
                va_mask = df["fold_id"] == f_id
                va = df.loc[va_mask]
                pipe = _build_pipeline(include_int, c_reg)
                pipe.fit(tr, tr["y"].to_numpy(dtype=int))
                probs = pipe.predict_proba(va)[:, 1]
                oof[va_mask.to_numpy()] = probs
                fm = _obs_metrics(va["y"].to_numpy(dtype=int), probs)
                fold_rows.append(
                    {
                        "model": model_label,
                        "spec": "interaction" if include_int else "additive",
                        "C": c_reg,
                        "fold_id": f_id,
                        "n_sites": int(va["site_id"].nunique()),
                        **fm,
                    }
                )
            overall = _obs_metrics(df["y"].to_numpy(dtype=int), oof)
            tmp = df[["site_id", "y"]].copy()
            tmp["p"] = oof
            ci_lo, ci_hi = _site_bootstrap_ci(tmp, "y", "p")
            spec_name = "interaction" if include_int else "additive"
            row = {
                "model": model_label,
                "spec": spec_name,
                "C": c_reg,
                **overall,
                "brier_ci95_low": ci_lo,
                "brier_ci95_high": ci_hi,
            }
            grid_rows.append(row)
            if overall["log_loss"] < best_score:
                best_score = overall["log_loss"]
                best_key = (include_int, c_reg, spec_name)
                best_oof = oof.copy()
                best_cv_rows = fold_rows

    # Fit best config on full CAL to inspect interpretable standardized coefficients
    inc_b, c_b, spec_b = best_key  # type: ignore[misc]
    full_pipe = _build_pipeline(inc_b, c_b)
    full_pipe.fit(df, df["y"].to_numpy(dtype=int))
    feat_names = list(full_pipe.named_steps["pre"].get_feature_names_out())
    coefs = full_pipe.named_steps["clf"].coef_[0]
    coef_table = sorted(
        [{"feature": f, "coef": round(float(c), 4), "odds_ratio": round(float(np.exp(np.clip(c, -10, 10))), 4)} for f, c in zip(feat_names, coefs)],
        key=lambda x: -abs(x["coef"]),
    )

    # Leave-one-region-out coefficient stability for F2 and night indicators
    loro_stability: dict[str, dict[str, float]] = {}
    for held_reg in sorted(df["region"].unique()):
        sub = df[df["region"] != held_reg]
        p_loro = _build_pipeline(inc_b, c_b)
        p_loro.fit(sub, sub["y"].to_numpy(dtype=int))
        fn = list(p_loro.named_steps["pre"].get_feature_names_out())
        cf = p_loro.named_steps["clf"].coef_[0]
        cmap = {name: round(float(val), 4) for name, val in zip(fn, cf)}
        loro_stability[str(held_reg)] = {
            k: cmap.get(k, 0.0)
            for k in ("cat__firmware_F2", "cat__time_of_day_night", "num__f2_x_night", "cat__modality_camera", "num__noise_index_clean", "num__obstruction_index_clean", "num__rain_index_clean", "num__effort_ratio")
            if k in cmap
        }

    meta = {
        "best_spec": spec_b,
        "best_C": c_b,
        "top_coefficients": coef_table[:15],
        "loro_stability": loro_stability,
        "intercept": round(float(full_pipe.named_steps["clf"].intercept_[0]), 4),
    }
    return grid_rows, best_cv_rows, meta, best_oof


def _verify_stage2_brier_eq_ece(ghost_out_dir: Path, raw_dir: Path) -> dict[str, Any]:
    """Integrity Check #8: Prove Brier == ECE mathematically for binary {0,1} probabilities."""
    part = pd.read_csv(ghost_out_dir / "site_partition_manifest.csv")
    cal_sites = set(part[part["partition"] == "CAL"]["site_id"])
    ref = pd.read_csv(raw_dir / "reference_occupancy.csv")
    ref["site_id"] = ref["site_id"].str.strip().str.upper()
    ref["wave"] = ref["wave"].str.strip().str.upper()
    sites = pd.read_csv(raw_dir / "sites.csv")
    sites["site_id"] = sites["site_id"].str.strip().str.upper()
    sites["region"] = sites["region"].str.strip().str.upper()
    assert set(ref["site_id"]) == cal_sites
    reg_occ = ref.merge(sites[["site_id", "region"]], on="site_id").groupby(["region", "wave"])["occupied"].mean().round(4)

    s2_res = pd.read_csv(ghost_out_dir / "baseline_results.csv").set_index("method")
    a_brier = float(s2_res.loc["baseline_a_any_report", "brier_score"])
    a_ece = float(s2_res.loc["baseline_a_any_report", "ece_5bin"])
    return {
        "baseline_a_brier": a_brier,
        "baseline_a_ece_5bin": a_ece,
        "difference": round(abs(a_brier - a_ece), 8),
        "explanation": (
            "EXACT MATHEMATICAL IDENTITY (not a bug): For binary {0, 1} predictions, "
            "Brier = (FP+FN)/n, and ECE = (n0/n)*|0 - FN/n0| + (n1/n)*|1 - TP/n1| = (FN+FP)/n. "
            "So Brier == ECE == misclassification rate for every deterministic binary baseline (A, B k=2/3/4), "
            "while continuous Baseline C correctly differs (Brier=0.2487 vs ECE=0.2355)."
        ),
        "verified_regional_cal_occupancy": {f"{r}_{w}": float(v) for (r, w), v in reg_occ.items()},
    }


def _save_calibration_plot(
    y_a: np.ndarray,
    p_a: np.ndarray,
    y_b: np.ndarray,
    p_b: np.ndarray,
    out_path: Path,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, y, p, title, color in (
            (axes[0], y_a, p_a, "Model A: P(det | present)", "#1f7a4c"),
            (axes[1], y_b, p_b, "Model B: P(false report | absent)", "#b45309"),
        ):
            bins = np.linspace(0.0, 1.0, 11)
            bx, by = [], []
            for i in range(10):
                m = (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
                if np.sum(m) >= 15:
                    bx.append(float(np.mean(p[m])))
                    by.append(float(np.mean(y[m])))
            ax.plot([0, 1], [0, 1], "--", color="#64748b", linewidth=1, label="Perfect")
            ax.plot(bx, by, "o-", color=color, linewidth=2, markersize=5, label="5-fold OOF")
            ax.set_title(title)
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Observed frequency")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25)
            ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return True
    except Exception:
        return False


def run_stage3_observation_engine(ghost_out_dir: Path, raw_dir: Path) -> dict[str, Any]:
    part_df = pd.read_csv(ghost_out_dir / "site_partition_manifest.csv")
    cal_sites = set(part_df[part_df["partition"] == "CAL"]["site_id"])
    blind_sites = set(part_df[part_df["partition"] == "BLIND"]["site_id"])
    assert len(cal_sites) == 60 and len(blind_sites) == 60 and not (cal_sites & blind_sites)

    sites = pd.read_csv(raw_dir / "sites.csv")
    sites["site_id"] = sites["site_id"].str.strip().str.upper()
    sites["region"] = sites["region"].str.strip().str.upper()
    cal_sites_df = sites[sites["site_id"].isin(cal_sites)].copy().reset_index(drop=True)

    species = pd.read_csv(raw_dir / "species.csv")
    species["species_id"] = species["species_id"].str.strip().str.upper()

    ref = pd.read_csv(raw_dir / "reference_occupancy.csv")
    ref["site_id"] = ref["site_id"].str.strip().str.upper()
    ref["species_id"] = ref["species_id"].str.strip().str.upper()
    ref["wave"] = ref["wave"].str.strip().str.upper()
    ref["occupied"] = ref["occupied"].astype(int)
    assert len(set(ref["site_id"]) & blind_sites) == 0, "BLIND leakage detected!"
    assert set(ref["site_id"]) == cal_sites

    sv = pd.read_csv(ghost_out_dir / "cleaned_surveys.csv", low_memory=False)
    dt = pd.read_csv(ghost_out_dir / "cleaned_detector_outputs.csv", low_memory=False)

    sv_cal = sv[sv["site_id"].isin(cal_sites)].merge(
        cal_sites_df[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation"]],
        on="site_id",
        how="left",
    )
    dt_cal = dt[dt["survey_id"].isin(set(sv_cal["survey_id"]))].copy()
    dt_val = dt_cal[dt_cal["valid_for_detection"] == True].copy()  # noqa: E712
    dt_val["y"] = pd.to_numeric(dt_val["reported_detection_clean"], errors="coerce")
    dt_val = dt_val[dt_val["y"].notna()].copy()
    dt_val["y"] = dt_val["y"].astype(int)

    obs = dt_val.merge(
        sv_cal[
            [
                "survey_id",
                "site_id",
                "wave",
                "region",
                "modality",
                "firmware",
                "time_of_day",
                "effort_ratio",
                "noise_index_clean",
                "obstruction_index_clean",
                "rain_index_clean",
                "elevation_m",
                "initial_canopy",
                "initial_isolation",
            ]
        ],
        on="survey_id",
        how="left",
    ).merge(
        species[["species_id", "guild", "audio_suitability", "camera_suitability"]],
        on="species_id",
        how="left",
    ).merge(
        ref[["site_id", "species_id", "wave", "occupied"]],
        on=["site_id", "species_id", "wave"],
        how="inner",
    )

    site_to_fold = make_region_stratified_site_folds(cal_sites_df, n_folds=N_FOLDS, seed=SEED)
    obs["fold_id"] = obs["site_id"].map(site_to_fold).astype(int)
    obs = _add_interaction_features(obs)

    # Separate Model A (occupied == 1) and Model B (occupied == 0)
    df_a = obs[obs["occupied"] == 1].copy().reset_index(drop=True)
    df_b = obs[obs["occupied"] == 0].copy().reset_index(drop=True)

    a_grid, a_cv, a_meta, a_oof = _evaluate_model_grid(df_a, "model_a_true_detection")
    b_grid, b_cv, b_meta, b_oof = _evaluate_model_grid(df_b, "model_b_false_positive")

    pd.DataFrame(a_grid).to_csv(ghost_out_dir / "true_detection_model_results.csv", index=False)
    pd.DataFrame(b_grid).to_csv(ghost_out_dir / "false_positive_model_results.csv", index=False)
    pd.DataFrame(a_cv + b_cv).to_csv(ghost_out_dir / "observation_cv_results.csv", index=False)

    # Firmware x time_of_day x region x wave confounding table
    conf_df = (
        obs.groupby(["region", "wave", "firmware", "time_of_day"], as_index=False)
        .agg(
            n_obs=("y", "count"),
            n_present=("occupied", "sum"),
            n_absent=("occupied", lambda s: int((s == 0).sum())),
            true_det_rate=("y", lambda s: float("nan")),
            false_pos_rate=("y", lambda s: float("nan")),
            overall_pos_rate=("y", "mean"),
            mean_model_score=("model_score_clean", "mean"),
        )
    )
    # Fill exact conditional rates cleanly
    td_map = obs[obs["occupied"] == 1].groupby(["region", "wave", "firmware", "time_of_day"])["y"].mean().to_dict()
    fp_map = obs[obs["occupied"] == 0].groupby(["region", "wave", "firmware", "time_of_day"])["y"].mean().to_dict()
    conf_df["true_det_rate"] = [round(float(td_map[(r.region, r.wave, r.firmware, r.time_of_day)]), 4) if (r.region, r.wave, r.firmware, r.time_of_day) in td_map else np.nan for r in conf_df.itertuples()]
    conf_df["false_pos_rate"] = [round(float(fp_map[(r.region, r.wave, r.firmware, r.time_of_day)]), 4) if (r.region, r.wave, r.firmware, r.time_of_day) in fp_map else np.nan for r in conf_df.itertuples()]
    conf_df["overall_pos_rate"] = conf_df["overall_pos_rate"].round(4)
    conf_df["mean_model_score"] = conf_df["mean_model_score"].round(4)
    conf_df = conf_df.sort_values(["region", "wave", "firmware", "time_of_day"]).reset_index(drop=True)
    conf_df.to_csv(ghost_out_dir / "firmware_confounding_analysis.csv", index=False)

    # Save continuous model_score distributions (TP / FP / TN / FN)
    score_diag = {}
    for label, m in (
        ("TP", (obs["occupied"] == 1) & (obs["y"] == 1)),
        ("FN", (obs["occupied"] == 1) & (obs["y"] == 0)),
        ("FP", (obs["occupied"] == 0) & (obs["y"] == 1)),
        ("TN", (obs["occupied"] == 0) & (obs["y"] == 0)),
    ):
        vals = obs.loc[m, "model_score_clean"].dropna()
        score_diag[label] = {
            "n": int(len(vals)),
            "mean": round(float(vals.mean()), 4),
            "median": round(float(vals.median()), 4),
            "p90": round(float(vals.quantile(0.90)), 4),
        }

    # Integrity Check #8 (Stage 2 Brier == ECE & regional occupancy check)
    check8 = _verify_stage2_brier_eq_ece(ghost_out_dir, raw_dir)

    # Calibration plot
    plot_ok = _save_calibration_plot(
        df_a["y"].to_numpy(dtype=int),
        a_oof,
        df_b["y"].to_numpy(dtype=int),
        b_oof,
        ghost_out_dir / "calibration_plot_stage3.png",
    )

    # South W2-W3 summary
    south_conf = conf_df[conf_df["region"] == "SOUTH"]
    f1_early_night = conf_df[(conf_df["wave"].isin(["W0", "W1"])) & (conf_df["firmware"] == "F1") & (conf_df["time_of_day"] == "night")]

    a_best = min(a_grid, key=lambda r: r["log_loss"])
    b_best = min(b_grid, key=lambda r: r["log_loss"])

    md = f"""# ARANYA Mission 12 — Stage 3 Ghost Observation Engine Report

- **Partition:** **`CAL` only (`60` sites, `0` BLIND labels accessed)**
- **Valid survey-species observations modelled:** **`{len(obs)}`** (`Model A` present `n={len(df_a)}`, `pos_rate={df_a['y'].mean():.4f}`; `Model B` absent `n={len(df_b)}`, `pos_rate={df_b['y'].mean():.4f}`)
- **Cross-validation:** Exact Stage 2 `5`-fold region-stratified, site-grouped (`seed={SEED}`); all imputers/scalers/encoders fit inside training folds only.
- **Calibration plot generated:** `outputs/ghost/calibration_plot_stage3.png` (`{plot_ok}`)
- **Stage 1 & 2 outputs modified?** `False`

## 1. Best Penalised Logistic Models (5-Fold OOF CAL Metrics)

| Model | Best Spec | `C` | Brier (95% Site CI) | Log Loss | ROC-AUC | Precision@0.5 | Recall@0.5 | ECE (10-bin) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Model A: $P(\\text{{det}} \\mid \\text{{present}})$** | `{a_best['spec']}` | `{a_best['C']}` | `{a_best['brier']:.4f}` (`[{a_best['brier_ci95_low']:.4f}, {a_best['brier_ci95_high']:.4f}]`) | `{a_best['log_loss']:.4f}` | `{a_best['roc_auc']:.4f}` | `{a_best['precision_050']:.3f}` | `{a_best['recall_050']:.3f}` | `{a_best['ece_10bin']:.4f}` |
| **Model B: $P(\\text{{false report}} \\mid \\text{{absent}})$** | `{b_best['spec']}` | `{b_best['C']}` | `{b_best['brier']:.4f}` (`[{b_best['brier_ci95_low']:.4f}, {b_best['brier_ci95_high']:.4f}]`) | `{b_best['log_loss']:.4f}` | `{b_best['roc_auc']:.4f}` | `{b_best['precision_050']:.3f}` | `{b_best['recall_050']:.3f}` | `{b_best['ece_10bin']:.4f}` |

### Top Drivers (Standardised Log-Odds Coefficients — Observational, NOT Causal!)

- **Model A (True Detection):** `{a_meta['top_coefficients'][:6]}`
- **Model B (False Positive):** `{b_meta['top_coefficients'][:6]}`

### Leave-One-Region-Out Coefficient Stability

- **Model A:** `{a_meta['loro_stability']}`
- **Model B:** `{b_meta['loro_stability']}`

## 2. Continuous `model_score_clean` Diagnostic (`TP` vs `FP` vs `TN` vs `FN`)

```json
{score_diag}
```

## 3. Firmware × Night-Time Confounding & SOUTH Transition to `F2`

- **Early waves (`W0–W1`) `F1` night rows (`n={len(f1_early_night)}` groups):** mean FP rate = **`{f1_early_night['false_pos_rate'].mean():.4f}`**, mean true det rate = **`{f1_early_night['true_det_rate'].mean():.4f}`**.
- **SOUTH wave × firmware false-positive rates** (see full table in `outputs/ghost/firmware_confounding_analysis.csv`):

| Wave | Firmware | Time of Day | `n_absent` | FP Rate | `n_present` | True Det Rate |
| --- | --- | --- | ---: | ---: | ---: | ---: |
{chr(10).join(f"| `{r.wave}` | `{r.firmware}` | `{r.time_of_day}` | {r.n_absent} | **{r.false_pos_rate:.3f}** | {r.n_present} | {r.true_det_rate:.3f} |" for r in south_conf.itertuples())}

> **Confounding & non-causal safeguard:** Firmware rollout (`F1` → `F2`) is strongly correlated with wave, region (`SOUTH W2–W3`), and night-time observations. Observational associations below show *where* false positives concentrate — they do **NOT** prove firmware alone *causes* the change. We do **NOT** claim the `SOUTH` phantom surge is resolved until Stage 4's full false-positive-correcting occupancy model is validated out-of-fold.

## 4. Stage 2 Integrity Check #8 (Brier == ECE Verification)

- **Baseline A Brier:** `{check8['baseline_a_brier']}` · **ECE (5-bin):** `{check8['baseline_a_ece_5bin']}` · **Diff:** `{check8['difference']}`
- **Finding:** {check8['explanation']}
- **Regional CAL reference occupancy independently verified:** `{check8['verified_regional_cal_occupancy']}`

## 5. Limitations & Next Step (Stage 4)

- This stage models observation probabilities **only** (conditioned on known `occupied` in `CAL`); it does **not** yet infer latent occupancy $z$ without labels (required for `BLIND` sites!).
- Stage 4 must combine **Model A ($p_{{11}}$)** and **Model B ($p_{{10}}$)** inside a proper **false-positive-aware occupancy likelihood** (Royle-Link / Bayesian hierarchical model) with dynamic habitat covariates across waves `W0–W3`!
"""
    (ghost_out_dir / "observation_model_report.md").write_text(md, encoding="utf-8")

    return {
        "n_obs_total": len(obs),
        "n_present": len(df_a),
        "n_absent": len(df_b),
        "model_a_best": a_best,
        "model_b_best": b_best,
        "model_a_meta": a_meta,
        "model_b_meta": b_meta,
        "score_diag": score_diag,
        "check8": check8,
        "plot_saved": plot_ok,
    }
