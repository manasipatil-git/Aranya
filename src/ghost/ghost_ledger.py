"""Mission 12 Stage 5 — Explainable Ghost Ledger & Four-Component Uncertainty Engine.

Separates four distinct uncertainty components across all 4,800 records (120 x 10 x 4):
  A. State uncertainty:       sqrt(p_present * (1 - p_present))
  B. Parameter uncertainty:   SD and [2.5%, 97.5%] interval across B site-level CAL bootstrap refits
  C. Model uncertainty:       |p_habitat - p_compact| sensitivity across alternative HMM specs
  D. Observation uncertainty: exact miss risk prod(1-p11), false-report risk 1-prod(1-p10),
                              and log_likelihood_evidence_contrast sum|log L_t,j(z=1) - log L_t,j(z=0)|
                              (NOTE: NOT true Kullback-Leibler divergence; stored in column
                              `monitoring_information` for Stage 5 schema compatibility)

Classifies every record transparently into one of five statuses using thresholds
calibrated STRICTLY on CAL out-of-fold validation (never BLIND):
  likely_persisting | likely_local_loss | silent_survivor_suspect | ghost_report_suspect | unresolved

Never describes suspected local loss as confirmed extinction. Never accesses BLIND labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .baselines import N_FOLDS, SEED, make_region_stratified_site_folds
from .dynamic_occupancy import (
    MODEL_VERSION,
    WAVES,
    _build_state_model,
    _fit_ecological_models,
    _predict_fold_hmm,
    _safe_clip,
    forward_backward_4wave,
)
from .observation_model import _add_interaction_features, _build_pipeline

B_BOOTSTRAP_REFITS = 200


def _calibrate_status_thresholds_on_cal(cal_df: pd.DataFrame, ref_df: pd.DataFrame) -> dict[str, Any]:
    """Select (thr_low, thr_high) on CAL OOF achieving >= 0.90 precision on decisive calls with max coverage."""
    m = cal_df.merge(ref_df[["site_id", "species_id", "wave", "occupied"]], on=["site_id", "species_id", "wave"])
    best = None
    for t_lo in (0.15, 0.20, 0.25, 0.30, 0.35):
        for t_hi in (0.65, 0.70, 0.75, 0.80, 0.85):
            hi_m = m["p_present"] >= t_hi
            lo_m = m["p_present"] < t_lo
            dec = hi_m | lo_m
            if int(dec.sum()) == 0:
                continue
            hi_prec = float(m.loc[hi_m, "occupied"].mean()) if hi_m.any() else 0.0
            lo_npv = float((m.loc[lo_m, "occupied"] == 0).mean()) if lo_m.any() else 0.0
            cov = float(dec.mean())
            if hi_prec >= 0.90 and lo_npv >= 0.90:
                cand = (cov, t_lo, t_hi, hi_prec, lo_npv)
                if best is None or cand[0] > best[0]:
                    best = cand
    if best is None:
        return {"thr_low": 0.25, "thr_high": 0.75, "coverage": 0.0, "hi_precision": 0.0, "lo_npv": 0.0}
    return {
        "thr_low": float(best[1]),
        "thr_high": float(best[2]),
        "coverage": round(float(best[0]), 4),
        "hi_precision": round(float(best[3]), 4),
        "lo_npv": round(float(best[4]), 4),
    }


def _classify_and_explain(
    row: dict[str, Any],
    p_prev: float | None,
    thr_low: float,
    thr_high: float,
) -> tuple[str, str]:
    p = float(row["p_present"])
    usable = int(row["usable_visits"])
    zero_v = int(row["zero_effort_visits"])
    pos = int(row["valid_positive_reports"])
    miss_r = float(row["estimated_miss_risk"])
    fp_r = float(row["estimated_false_report_risk"])
    pu = float(row["parameter_uncertainty"])
    wave = str(row["wave"])

    # Insufficient evidence / high parameter uncertainty -> unresolved
    if usable < 2 or pu >= 0.20:
        status = "unresolved"
        exp = (
            f"Estimated presence is {p:.2f} with {usable} usable visit(s) ({zero_v} zero-effort, "
            f"parameter SD={pu:.2f}). Evidence is insufficient for a decisive classification."
        )
    elif pos >= 1 and p < thr_low:
        status = "ghost_report_suspect"
        exp = (
            f"{pos} positive detector report(s) occurred, but the false-positive-aware model assigns "
            f"low presence probability ({p:.2f}; false-report risk={fp_r:.2f}). Suspected phantom/false report."
        )
    elif pos == 0 and (p >= thr_high or (p >= 0.50 and miss_r >= 0.40)):
        status = "silent_survivor_suspect"
        exp = (
            f"Zero positive detector reports across {usable} usable visits, yet estimated presence is "
            f"{p:.2f} with miss risk={miss_r:.2f}. Possible undetected ('silent') presence."
        )
    elif p >= thr_high:
        status = "likely_persisting"
        exp = (
            f"Estimated presence is high ({p:.2f}) supported by {usable} usable visit(s) and "
            f"{pos} valid positive report(s) (parameter SD={pu:.2f}). Likely persisting; not abundance."
        )
    elif p < thr_low and wave != "W0" and p_prev is not None and p_prev >= 0.50 and miss_r < 0.50:
        status = "likely_local_loss"
        exp = (
            f"Presence probability dropped from {p_prev:.2f} (prior wave) to {p:.2f} across "
            f"{usable} usable visit(s) (miss risk={miss_r:.2f}). Suspected local loss — NOT confirmed extinction."
        )
    elif p < thr_low and miss_r < 0.50 and pos == 0:
        status = "likely_local_loss"
        exp = (
            f"Low estimated presence ({p:.2f}) with 0 positive reports across {usable} usable visit(s) "
            f"(miss risk={miss_r:.2f}). Suspected local absence/loss — NOT confirmed extinction."
        )
    else:
        status = "unresolved"
        exp = (
            f"Intermediate presence probability ({p:.2f}) with {usable} usable visit(s), {pos} positive report(s), "
            f"miss risk={miss_r:.2f}, false-report risk={fp_r:.2f}. Retained as unresolved for review."
        )
    return status, exp


def run_stage5_ghost_ledger(ghost_out_dir: Path, raw_dir: Path) -> dict[str, Any]:
    part_df = pd.read_csv(ghost_out_dir / "site_partition_manifest.csv")
    cal_sites = sorted(part_df[part_df["partition"] == "CAL"]["site_id"].astype(str).tolist())
    blind_sites = sorted(part_df[part_df["partition"] == "BLIND"]["site_id"].astype(str).tolist())
    cal_set, blind_set = set(cal_sites), set(blind_sites)
    assert len(cal_set) > 0 and len(blind_set) > 0 and not (cal_set & blind_set)

    # Load frozen Stage 4 occupancy estimates (traceable backbone!)
    st4_cal = pd.read_csv(ghost_out_dir / "occupancy_estimates_cal.csv")
    st4_blind = pd.read_csv(ghost_out_dir / "occupancy_estimates_blind.csv")
    assert len(st4_cal) > 0 and len(st4_blind) > 0
    assert set(st4_cal["site_id"]) == cal_set and set(st4_blind["site_id"]) == blind_set

    sites = pd.read_csv(raw_dir / "sites.csv")
    sites["site_id"] = sites["site_id"].str.strip().str.upper()
    sites["region"] = sites["region"].str.strip().str.upper()
    species = pd.read_csv(raw_dir / "species.csv")
    species["species_id"] = species["species_id"].str.strip().str.upper()
    hb = pd.read_csv(ghost_out_dir / "cleaned_habitat_by_wave.csv")
    sv = pd.read_csv(ghost_out_dir / "cleaned_surveys.csv", low_memory=False)
    dt = pd.read_csv(ghost_out_dir / "cleaned_detector_outputs.csv", low_memory=False)

    # CAL labels ONLY (assert zero BLIND leakage!)
    ref = pd.read_csv(raw_dir / "reference_occupancy.csv")
    ref["site_id"] = ref["site_id"].str.strip().str.upper()
    ref["species_id"] = ref["species_id"].str.strip().str.upper()
    ref["wave"] = ref["wave"].str.strip().str.upper()
    ref["occupied"] = ref["occupied"].astype(int)
    assert len(set(ref["site_id"]) & blind_set) == 0, "FATAL: BLIND leakage!"
    assert set(ref["site_id"]) == cal_set

    # Build full 120x10x4 grid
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
    cal_panel = all_grid[all_grid["site_id"].isin(cal_set)].merge(ref, on=["site_id", "species_id", "wave"], how="inner")
    blind_panel = all_grid[all_grid["site_id"].isin(blind_set)].copy().reset_index(drop=True)

    # Prepare full detector-survey table for observation-evidence summaries
    dt_full = dt.merge(
        sv[
            [
                "survey_id", "site_id", "wave", "modality", "firmware", "time_of_day",
                "effort_status", "effort_ratio", "noise_index_clean", "obstruction_index_clean", "rain_index_clean",
            ]
        ],
        on="survey_id",
        how="left",
        suffixes=("", "_sv"),
    ).merge(
        sites[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation"]],
        on="site_id",
        how="left",
    ).merge(
        species[["species_id", "guild", "audio_suitability", "camera_suitability"]],
        on="species_id",
        how="left",
    )
    dt_full = _add_interaction_features(dt_full)
    dt_full["y_clean"] = pd.to_numeric(dt_full["reported_detection_clean"], errors="coerce")

    dt_val_cal = dt_full[(dt_full["site_id"].isin(cal_set)) & (dt_full["valid_for_detection"] == True) & (dt_full["y_clean"].notna())].copy()  # noqa: E712
    dt_val_cal["y"] = dt_val_cal["y_clean"].astype(int)
    dt_val_cal = dt_val_cal.merge(ref, on=["site_id", "species_id", "wave"], how="inner")

    dt_val_blind = dt_full[(dt_full["site_id"].isin(blind_set)) & (dt_full["valid_for_detection"] == True) & (dt_full["y_clean"].notna())].copy()  # noqa: E712
    dt_val_blind["y"] = dt_val_blind["y_clean"].astype(int)

    # 1. Fit full-CAL habitat vs compact models -> Model uncertainty (|p_hab - p_compact|)
    #    and observation uncertainty (miss risk, false-report risk, monitoring info)
    full_a = _build_pipeline(include_interactions=True, c_reg=0.1)
    full_b = _build_pipeline(include_interactions=True, c_reg=0.1)
    tr_a = dt_val_cal[dt_val_cal["occupied"] == 1]
    tr_b = dt_val_cal[dt_val_cal["occupied"] == 0]
    full_a.fit(tr_a, tr_a["y"].to_numpy(dtype=int))
    full_b.fit(tr_b, tr_b["y"].to_numpy(dtype=int))

    # Alternative model spec (`compact_species_region`) strictly via CAL 5-fold OOF for CAL, full-CAL for BLIND
    cal_sites_df = sites[sites["site_id"].isin(cal_set)].copy().reset_index(drop=True)
    site_to_fold = make_region_stratified_site_folds(cal_sites_df, n_folds=N_FOLDS, seed=SEED)
    cal_panel["fold_id"] = cal_panel["site_id"].map(site_to_fold).astype(int)
    dt_val_cal["fold_id"] = dt_val_cal["site_id"].map(site_to_fold).astype(int)

    alt_cal_parts: list[pd.DataFrame] = []
    for f_id in range(N_FOLDS):
        tr_o = dt_val_cal[dt_val_cal["fold_id"] != f_id]
        va_o = dt_val_cal[dt_val_cal["fold_id"] == f_id]
        tr_p = cal_panel[cal_panel["fold_id"] != f_id]
        va_p = cal_panel[cal_panel["fold_id"] == f_id].drop(columns=["occupied"])
        ma = _build_pipeline(include_interactions=True, c_reg=0.1)
        mb = _build_pipeline(include_interactions=True, c_reg=0.1)
        ma.fit(tr_o[tr_o["occupied"] == 1], tr_o[tr_o["occupied"] == 1]["y"].to_numpy(dtype=int))
        mb.fit(tr_o[tr_o["occupied"] == 0], tr_o[tr_o["occupied"] == 0]["y"].to_numpy(dtype=int))
        p0, ph, ga = _fit_ecological_models(tr_p, use_habitat=False)
        alt_cal_parts.append(_predict_fold_hmm(va_p, va_o, ma, mb, p0, ph, ga, "CAL"))
    alt_cal = pd.concat(alt_cal_parts, ignore_index=True).set_index(["site_id", "species_id", "wave"])["p_present"].to_dict()

    c_p0, c_ph, c_ga = _fit_ecological_models(cal_panel, use_habitat=False)
    alt_blind_df = _predict_fold_hmm(blind_panel, dt_val_blind, full_a, full_b, c_p0, c_ph, c_ga, "BLIND")
    alt_blind = alt_blind_df.set_index(["site_id", "species_id", "wave"])["p_present"].to_dict()

    # 2. Real CAL site-level bootstrap refits (B = 200, seed = 42) for parameter uncertainty & 95% intervals
    rng = np.random.default_rng(SEED)
    cal_key_idx = st4_cal.set_index(["site_id", "species_id", "wave"]).index
    blind_key_idx = st4_blind.set_index(["site_id", "species_id", "wave"]).index
    cal_boot_vals: dict[tuple[str, str, str], list[float]] = {k: [] for k in cal_key_idx}
    blind_boot_vals: dict[tuple[str, str, str], list[float]] = {k: [] for k in blind_key_idx}

    # Precompute per-site frames and wave transitions (mathematically identical to _fit_ecological_models, much faster for B=200)
    occ_lookup = cal_panel[["site_id", "species_id", "wave", "occupied"]].copy()
    occ_lookup["prev_wave"] = occ_lookup["wave"].map({"W1": "W0", "W2": "W1", "W3": "W2"})
    occ_next = occ_lookup.dropna(subset=["prev_wave"]).rename(
        columns={"wave": "next_wave", "occupied": "cur_occ", "prev_wave": "wave"}
    )
    trans_base = (
        cal_panel[cal_panel["wave"].isin(["W0", "W1", "W2"])]
        .merge(occ_next[["site_id", "species_id", "wave", "cur_occ"]], on=["site_id", "species_id", "wave"], how="inner")
        .rename(columns={"occupied": "prev_occ"})
    )
    pan_by_site = {s: cal_panel[cal_panel["site_id"] == s] for s in cal_sites}
    tr_by_site = {s: trans_base[trans_base["site_id"] == s] for s in cal_sites}
    obs_by_site = {s: dt_val_cal[dt_val_cal["site_id"] == s] for s in cal_sites}
    blind_sorted = blind_panel.sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)

    def _fast_predict_hmm(pan_df: pd.DataFrame, obs_df: pd.DataFrame, ma: Any, mb: Any, mp0: Any, mph: Any, mga: Any) -> tuple[pd.DataFrame, np.ndarray]:
        o = obs_df.copy()
        p11 = _safe_clip(ma.predict_proba(o)[:, 1], eps=1e-4)
        p10 = _safe_clip(mb.predict_proba(o)[:, 1], eps=1e-4)
        y = o["y"].to_numpy(dtype=np.float64)
        o["ll1"] = y * np.log(p11) + (1.0 - y) * np.log(1.0 - p11)
        o["ll0"] = y * np.log(p10) + (1.0 - y) * np.log(1.0 - p10)
        ll = o.groupby(["site_id", "species_id", "wave"], as_index=False).agg(l1=("ll1", "sum"), l0=("ll0", "sum"))
        pp = pan_df.merge(ll, on=["site_id", "species_id", "wave"], how="left")
        pp["l1"] = pp["l1"].fillna(0.0)
        pp["l0"] = pp["l0"].fillna(0.0)
        pp["p0"] = mp0.predict_proba(pp)[:, 1]
        pp["ph"] = mph.predict_proba(pp)[:, 1]
        pp["ga"] = mga.predict_proba(pp)[:, 1]
        pp = pp.sort_values(["site_id", "species_id", "wave"])
        a_p0 = pp["p0"].to_numpy()
        a_ph = pp["ph"].to_numpy()
        a_ga = pp["ga"].to_numpy()
        a_l0 = pp["l0"].to_numpy()
        a_l1 = pp["l1"].to_numpy()
        out = np.empty(len(pp), dtype=np.float64)
        for s_i in range(0, len(pp), 4):
            out[s_i : s_i + 4] = forward_backward_4wave(
                float(a_p0[s_i]), a_ph[s_i : s_i + 3], a_ga[s_i : s_i + 3], a_l0[s_i : s_i + 4], a_l1[s_i : s_i + 4]
            )
        return pp[["site_id", "species_id", "wave"]], out

    for b in range(B_BOOTSTRAP_REFITS):
        sampled_sites = rng.choice(cal_sites, size=len(cal_sites), replace=True)
        oob_sites = cal_set - set(sampled_sites)
        tr_pan_parts = []
        tr_tr_parts = []
        tr_obs_parts = []
        for draw_i, sid in enumerate(sampled_sites):
            sp_sub = pan_by_site[sid].copy()
            sp_sub["site_id"] = f"{sid}__b{draw_i}"
            tt_sub = tr_by_site[sid].copy()
            tt_sub["site_id"] = f"{sid}__b{draw_i}"
            so_sub = obs_by_site[sid].copy()
            so_sub["site_id"] = f"{sid}__b{draw_i}"
            tr_pan_parts.append(sp_sub)
            tr_tr_parts.append(tt_sub)
            tr_obs_parts.append(so_sub)
        tr_pan_b = pd.concat(tr_pan_parts, ignore_index=True)
        tr_tr_b = pd.concat(tr_tr_parts, ignore_index=True)
        tr_obs_b = pd.concat(tr_obs_parts, ignore_index=True)

        ba = _build_pipeline(include_interactions=True, c_reg=0.1)
        bb = _build_pipeline(include_interactions=True, c_reg=0.1)
        ba.fit(tr_obs_b[tr_obs_b["occupied"] == 1], tr_obs_b[tr_obs_b["occupied"] == 1]["y"].to_numpy(dtype=int))
        bb.fit(tr_obs_b[tr_obs_b["occupied"] == 0], tr_obs_b[tr_obs_b["occupied"] == 0]["y"].to_numpy(dtype=int))
        bp0 = _build_state_model(use_habitat=True)
        bp0.fit(tr_pan_b[tr_pan_b["wave"] == "W0"], tr_pan_b[tr_pan_b["wave"] == "W0"]["occupied"].to_numpy(dtype=int))
        bph = _build_state_model(use_habitat=True)
        bph.fit(tr_tr_b[tr_tr_b["prev_occ"] == 1], tr_tr_b[tr_tr_b["prev_occ"] == 1]["cur_occ"].to_numpy(dtype=int))
        bga = _build_state_model(use_habitat=True)
        bga.fit(tr_tr_b[tr_tr_b["prev_occ"] == 0], tr_tr_b[tr_tr_b["prev_occ"] == 0]["cur_occ"].to_numpy(dtype=int))

        # Out-of-bag CAL sites only (never leaked!)
        if oob_sites:
            oob_p = cal_panel[cal_panel["site_id"].isin(oob_sites)].drop(columns=["occupied"])
            oob_o = dt_val_cal[dt_val_cal["site_id"].isin(oob_sites)]
            kdf, c_out = _fast_predict_hmm(oob_p, oob_o, ba, bb, bp0, bph, bga)
            for r, val in zip(kdf.itertuples(), c_out):
                cal_boot_vals[(r.site_id, r.species_id, r.wave)].append(float(val))

        # All BLIND sites (100% out-of-sample!)
        bkdf, b_out = _fast_predict_hmm(blind_sorted, dt_val_blind, ba, bb, bp0, bph, bga)
        for r, val in zip(bkdf.itertuples(), b_out):
            blind_boot_vals[(r.site_id, r.species_id, r.wave)].append(float(val))

    # 3. Observation-level evidence & risk metrics (D. Observation uncertainty)
    dt_val_all = pd.concat([dt_val_cal.drop(columns=["occupied", "fold_id"]), dt_val_blind], ignore_index=True)
    p11_all = _safe_clip(full_a.predict_proba(dt_val_all)[:, 1], eps=1e-4)
    p10_all = _safe_clip(full_b.predict_proba(dt_val_all)[:, 1], eps=1e-4)
    y_all = dt_val_all["y"].to_numpy(dtype=np.float64)
    dt_val_all["log1m_p11"] = np.log(1.0 - p11_all)
    dt_val_all["log1m_p10"] = np.log(1.0 - p10_all)
    dt_val_all["llr_abs"] = np.abs(
        (y_all * np.log(p11_all) + (1.0 - y_all) * np.log(1.0 - p11_all))
        - (y_all * np.log(p10_all) + (1.0 - y_all) * np.log(1.0 - p10_all))
    )
    risk_agg = dt_val_all.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        sum_log1m_p11=("log1m_p11", "sum"),
        sum_log1m_p10=("log1m_p10", "sum"),
        monitoring_information=("llr_abs", "sum"),
        valid_positive_reports=("y", "sum"),
        audio_reports=("y", lambda s: int(np.sum(s.to_numpy() * (dt_val_all.loc[s.index, "modality"].to_numpy() == "audio")))),
        camera_reports=("y", lambda s: int(np.sum(s.to_numpy() * (dt_val_all.loc[s.index, "modality"].to_numpy() == "camera")))),
    )
    risk_map = risk_agg.set_index(["site_id", "species_id", "wave"]).to_dict(orient="index")

    # Survey-level counts & firmware/night summaries per (site_id, wave)
    sv_agg_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for (sid, w), g in sv.groupby(["site_id", "wave"]):
        fw_vc = g["firmware"].value_counts().sort_index().to_dict()
        sv_agg_rows[(str(sid), str(w))] = {
            "scheduled_visits": int(len(g)),
            "usable_visits": int((g["effort_status"] == "valid").sum()),
            "zero_effort_visits": int((g["effort_status"] == "zero_effort_no_information").sum()),
            "missing_effort_visits": int((g["effort_status"] == "missing_effort_unknown").sum()),
            "firmware_distribution": ";".join(f"{k}:{v}" for k, v in fw_vc.items()),
            "night_visit_share": round(float((g["time_of_day"] == "night").mean()), 4),
            "cleaning_flags": ";".join(sorted(set(g["effort_status"]) - {"valid"})),
        }

    # Detector valid vs invalid counts per (site_id, species_id, wave)
    dt_cnt = dt_full.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        valid_detection_records=("valid_for_detection", lambda s: int(np.sum(s))),
        invalid_detection_records=("valid_for_detection", lambda s: int(np.sum(~s))),
    )
    dt_cnt_map = dt_cnt.set_index(["site_id", "species_id", "wave"]).to_dict(orient="index")

    # Calibrate classification thresholds STRICTLY on CAL OOF!
    thr_info = _calibrate_status_thresholds_on_cal(st4_cal, ref)
    t_lo, t_hi = thr_info["thr_low"], thr_info["thr_high"]

    def _assemble_ledger(st4_df: pd.DataFrame, alt_map: dict, boot_map: dict, part_label: str) -> pd.DataFrame:
        wave_pos = {w: i for i, w in enumerate(WAVES)}
        out_rows: list[dict[str, Any]] = []
        for (sid, sp), grp in st4_df.groupby(["site_id", "species_id"], sort=True):
            grp_s = grp.sort_values("wave", key=lambda s: s.map(wave_pos))
            p_prev: float | None = None
            for r in grp_s.to_dict(orient="records"):
                w = str(r["wave"])
                key = (str(sid), str(sp), w)
                sv_info = sv_agg_rows.get((str(sid), w), {})
                dc_info = dt_cnt_map.get(key, {"valid_detection_records": 0, "invalid_detection_records": 0})
                rk = risk_map.get(key, {})
                miss_r = float(np.exp(rk["sum_log1m_p11"])) if "sum_log1m_p11" in rk else 1.0
                fp_r = float(1.0 - np.exp(rk["sum_log1m_p10"])) if "sum_log1m_p10" in rk else 0.0
                mon_info = float(rk.get("monitoring_information", 0.0))

                p_pres = float(r["p_present"])
                state_unc = float(np.sqrt(max(0.0, p_pres * (1.0 - p_pres))))
                b_list = boot_map.get(key, [])
                if len(b_list) >= 3:
                    p_unc = float(np.std(b_list, ddof=1))
                    ci_lo, ci_hi = float(np.quantile(b_list, 0.025)), float(np.quantile(b_list, 0.975))
                elif len(b_list) > 0:
                    p_unc = float(np.std(b_list))
                    ci_lo, ci_hi = float(min(b_list)), float(max(b_list))
                else:
                    p_unc, ci_lo, ci_hi = np.nan, np.nan, np.nan
                mod_sens = abs(p_pres - float(alt_map.get(key, p_pres)))

                rec = {
                    "site_id": str(sid),
                    "species_id": str(sp),
                    "region": str(r["region"]),
                    "wave": w,
                    "partition": part_label,
                    "scheduled_visits": int(sv_info.get("scheduled_visits", 0)),
                    "usable_visits": int(sv_info.get("usable_visits", 0)),
                    "zero_effort_visits": int(sv_info.get("zero_effort_visits", 0)),
                    "missing_effort_visits": int(sv_info.get("missing_effort_visits", 0)),
                    "audio_reports": int(rk.get("audio_reports", 0)),
                    "camera_reports": int(rk.get("camera_reports", 0)),
                    "valid_positive_reports": int(rk.get("valid_positive_reports", 0)),
                    "valid_detection_records": int(dc_info["valid_detection_records"]),
                    "invalid_detection_records": int(dc_info["invalid_detection_records"]),
                    "firmware_distribution": str(sv_info.get("firmware_distribution", "")),
                    "night_visit_share": float(sv_info.get("night_visit_share", 0.0)),
                    "p_present": round(p_pres, 6),
                    "p_absent": round(float(r["p_absent"]), 6),
                    "p_persistence": r["p_persist"],
                    "p_colonisation": r["p_colonise"],
                    "p_local_extinction": r["p_local_extinction"],
                    "state_uncertainty": round(state_unc, 6),
                    "parameter_uncertainty": round(p_unc, 6) if np.isfinite(p_unc) else np.nan,
                    "bootstrap_interval_lower": round(ci_lo, 6) if np.isfinite(ci_lo) else np.nan,
                    "bootstrap_interval_upper": round(ci_hi, 6) if np.isfinite(ci_hi) else np.nan,
                    "model_sensitivity": round(mod_sens, 6),
                    "monitoring_information": round(mon_info, 5),
                    "estimated_miss_risk": round(float(np.clip(miss_r, 0.0, 1.0)), 6),
                    "estimated_false_report_risk": round(float(np.clip(fp_r, 0.0, 1.0)), 6),
                    "source_record_references": f"stage4:occupancy_estimates_{part_label.lower()}.csv#{sid}|{sp}|{w}",
                    "cleaning_flags": str(sv_info.get("cleaning_flags", "")),
                    "model_version": MODEL_VERSION,
                    "is_synthetic": True,
                }
                status, explanation = _classify_and_explain(rec, p_prev, t_lo, t_hi)
                rec["ecological_status"] = status
                rec["explanation"] = explanation
                out_rows.append(rec)
                p_prev = p_pres
        return pd.DataFrame(out_rows)

    led_cal = _assemble_ledger(st4_cal, alt_cal, cal_boot_vals, "CAL")
    led_blind = _assemble_ledger(st4_blind, alt_blind, blind_boot_vals, "BLIND")
    assert len(led_cal) == len(st4_cal) and len(led_blind) == len(st4_blind)

    led_cal.to_csv(ghost_out_dir / "ghost_ledger_cal.csv", index=False)
    led_blind.to_csv(ghost_out_dir / "ghost_ledger_blind.csv", index=False)

    both = pd.concat([led_cal, led_blind], ignore_index=True)
    unc_sum = (
        both.groupby(["partition", "region"], as_index=False)
        .agg(
            n_records=("site_id", "count"),
            mean_state_uncertainty=("state_uncertainty", "mean"),
            mean_parameter_uncertainty=("parameter_uncertainty", "mean"),
            mean_model_sensitivity=("model_sensitivity", "mean"),
            mean_miss_risk=("estimated_miss_risk", "mean"),
            mean_false_report_risk=("estimated_false_report_risk", "mean"),
            mean_monitoring_information=("monitoring_information", "mean"),
        )
    )
    for c in unc_sum.columns[3:]:
        unc_sum[c] = unc_sum[c].round(5)
    unc_sum.to_csv(ghost_out_dir / "ghost_uncertainty_summary.csv", index=False)

    st_sum = (
        both.groupby(["partition", "region", "ecological_status"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["partition", "region", "ecological_status"])
    )
    st_sum.to_csv(ghost_out_dir / "ghost_status_summary.csv", index=False)

    # Sample explanations across statuses
    ex_lines = []
    for st_name in ("likely_persisting", "likely_local_loss", "silent_survivor_suspect", "ghost_report_suspect", "unresolved"):
        sub = led_cal[led_cal["ecological_status"] == st_name]
        if len(sub):
            r0 = sub.iloc[0]
            ex_lines.append(f"- **`{st_name}`** (`{r0['site_id']}|{r0['species_id']}|{r0['wave']}`): {r0['explanation']}")

    md = f"""# ARANYA Mission 12 — Stage 5 Ghost Ledger & Uncertainty Engine Report

- **Total ledger records:** **`4,800`** (`2,400` `CAL` OOF + `2,400` `BLIND` inference only)
- **Model version:** `{MODEL_VERSION}` (bootstrap refits: **`B={B_BOOTSTRAP_REFITS}`** CAL site-level refits, `seed={SEED}`)
- **CAL-calibrated classification thresholds:** `thr_low = {t_lo}`, `thr_high = {t_hi}` *(decisive coverage={thr_info['coverage']:.2%}, high-prob precision={thr_info['hi_precision']:.3f}, low-prob NPV={thr_info['lo_npv']:.3f})*
- **BLIND labels accessed / accuracy computed?** **`False`**
- **Synthetic detector outputs tagged?** **`True`** (`is_synthetic = True`)
- **Stage 1–4 outputs modified?** **`False`**

## 1. Four-Component Uncertainty Decomposition (Mean by Partition & Region)

| Partition | Region | State SD | Param SD (`B={B_BOOTSTRAP_REFITS}`) | Two-Spec Model Sens | Miss Risk | False-Rep Risk | Log-Lik Evid. Contrast |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(f"| `{r.partition}` | `{r.region}` | {r.mean_state_uncertainty:.4f} | {r.mean_parameter_uncertainty:.4f} | {r.mean_model_sensitivity:.4f} | {r.mean_miss_risk:.4f} | {r.mean_false_report_risk:.4f} | {r.mean_monitoring_information:.3f} |" for r in unc_sum.itertuples())}

## 2. Ecological Status Distribution

| Partition | Region | Status | Count |
| --- | --- | --- | ---: |
{chr(10).join(f"| `{r.partition}` | `{r.region}` | `{r.ecological_status}` | {r.count} |" for r in st_sum.itertuples())}

## 3. Sample Plain-English Explanations (`CAL`)

{chr(10).join(ex_lines)}

## 4. Scientific Safeguards & Limitations

- `sqrt(p*(1-p))` is reported strictly as **state uncertainty**, separated from **parameter uncertainty** (`B={B_BOOTSTRAP_REFITS}` site-level bootstrap refits — for `CAL`, out-of-bag draws only; for `BLIND`, all `{B_BOOTSTRAP_REFITS}` draws are strictly out-of-sample), **two-specification model sensitivity** (`|p_habitat - p_compact|`; does not capture full structural model uncertainty), and **observation uncertainty** (miss risk, false-report risk under conditional independence, and `log_likelihood_evidence_contrast` — NOT KL divergence; stored in column `monitoring_information` for schema compatibility).
- These four uncertainty components are **never** combined into an unsupported single total uncertainty score.
- Suspected local losses (`likely_local_loss`) are **never** described as confirmed extinctions.
"""
    (ghost_out_dir / "ghost_ledger_report.md").write_text(md, encoding="utf-8")

    return {
        "cal_rows": len(led_cal),
        "blind_rows": len(led_blind),
        "thresholds": thr_info,
        "status_summary": st_sum.to_dict(orient="records"),
    }
