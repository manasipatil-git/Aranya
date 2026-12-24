"""Automated tests for Mission 12 Stage 6 — Monitoring Replay & Sensor Shadow Index."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ghost.sensor_shadow_index import compute_ssi_exact

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "ghost"


def test_ssi_mathematical_invariants() -> None:
    # 1. Zero usable visits -> SSI = 1.0, MIG = 0.0, miss_risk = 1.0, fp_risk = 0.0
    z = compute_ssi_exact(np.array([]), np.array([]))
    assert z["ssi"] == 1.0
    assert z["monitoring_info_gain_bits"] == 0.0
    assert z["miss_risk"] == 1.0
    assert z["false_report_risk"] == 0.0

    # 2. Uninformative sensor (p11 == p10) -> SSI = 1.0
    u = compute_ssi_exact(np.array([0.3, 0.3, 0.3]), np.array([0.3, 0.3, 0.3]))
    assert u["ssi"] == pytest.approx(1.0, abs=1e-5)

    # 3. Perfect sensor (p11 ~ 1, p10 ~ 0) -> SSI ~ 0.0
    p = compute_ssi_exact(np.array([0.9999]), np.array([0.0001]))
    assert p["ssi"] < 0.01
    assert p["monitoring_info_gain_bits"] > 0.99

    # 4. Adding informative visits strictly reduces SSI
    s1 = compute_ssi_exact(np.array([0.4]), np.array([0.05]))["ssi"]
    s3 = compute_ssi_exact(np.array([0.4, 0.4, 0.4]), np.array([0.05, 0.05, 0.05]))["ssi"]
    s6 = compute_ssi_exact(np.array([0.4] * 6), np.array([0.05] * 6))["ssi"]
    assert 0.0 <= s6 < s3 < s1 <= 1.0


@pytest.mark.parametrize("prior_p", [0.2, 0.5, 0.8])
def test_ssi_mc_fallback_respects_prior_and_is_reproducible(prior_p: float) -> None:
    p11 = np.array([0.65, 0.72, 0.45, 0.55, 0.80, 0.30, 0.60, 0.50])
    p10 = np.array([0.02, 0.08, 0.03, 0.12, 0.05, 0.04, 0.07, 0.06])
    exact = compute_ssi_exact(p11, p10, prior_p=prior_p, max_exact_k=12)
    mc_a = compute_ssi_exact(p11, p10, prior_p=prior_p, max_exact_k=4, mc_samples=2000, seed=42)
    mc_b = compute_ssi_exact(p11, p10, prior_p=prior_p, max_exact_k=4, mc_samples=2000, seed=42)
    assert mc_a["method"] == "mc_2000"
    assert mc_a["ssi"] == mc_b["ssi"]  # exact seed reproducibility
    # Multi-seed mean must match exact enumeration closely (unbiased prior-weighted stratification)
    means = [
        compute_ssi_exact(p11, p10, prior_p=prior_p, max_exact_k=4, mc_samples=2000, seed=s)["ssi"]
        for s in range(100, 125)
    ]
    assert abs(float(np.mean(means)) - exact["ssi"]) < 0.005


def test_stage6_outputs_separation_support_and_non_causal() -> None:
    rc_p = OUT_DIR / "monitoring_replay_cal.csv"
    rb_p = OUT_DIR / "monitoring_replay_blind.csv"
    sc_p = OUT_DIR / "sensor_shadow_cal.csv"
    sb_p = OUT_DIR / "sensor_shadow_blind.csv"
    rep_md_p = OUT_DIR / "ghost_stage6_monitoring_report.md"
    if not rc_p.is_file():
        pytest.skip("Run scripts/run_ghost_stage6_monitoring.py first.")

    rc, rb = pd.read_csv(rc_p), pd.read_csv(rb_p)
    sc, sb = pd.read_csv(sc_p), pd.read_csv(sb_p)

    # 4 scenarios x 3 regions x 4 waves = 48 rows per partition
    assert len(rc) == 48 and len(rb) == 48
    for df in (rc, rb):
        assert (df["analysis_type"] == "monitoring_condition_sensitivity_frozen_occupancy").all()
        assert (df["posterior_recomputed"] == False).all()  # noqa: E712
        assert (df["is_causal_estimate"] == False).all()  # noqa: E712
        assert (df["is_synthetic"] == True).all()  # noqa: E712
        assert "frozen_stage4_occ_mean" in df.columns
        assert "observed_raw_report_rate" in df.columns
        assert "model_implied_det_rate" in df.columns
        assert "valid_visit_effort_ratio_standardised" in set(df["scenario_name"])
        assert "occupied" not in df.columns
        # Scenario B in SOUTH W2-W3 explicitly flagged extrapolated
        s_ext = df[(df["scenario_code"] == "B") & (df["region"] == "SOUTH") & (df["wave"].isin(["W2", "W3"]))]
        assert (s_ext["data_support_status"] == "extrapolated_no_f1_overlap_in_wave").all()

    # Report excludes unsupported SOUTH Scenario B W3-W0 estimate
    if rep_md_p.is_file():
        md_text = rep_md_p.read_text(encoding="utf-8")
        assert "N/A (extrapolated)" in md_text
        assert "monitoring-condition sensitivity analysis" in md_text.lower()

    # SSI: 2,400 CAL + 2,400 BLIND, bounded [0, 1], distinct miss & FP risks, zero overlap
    assert len(sc) == 2400 and len(sb) == 2400
    assert (sc["ssi_method"] == "exact_enumeration").all()
    assert (sb["ssi_method"] == "exact_enumeration").all()
    assert len(set(sc["site_id"]) & set(sb["site_id"])) == 0
    for df in (sc, sb):
        assert ((df["ssi"] >= 0.0) & (df["ssi"] <= 1.0)).all()
        assert ((df["miss_risk"] >= 0.0) & (df["miss_risk"] <= 1.0)).all()
        assert ((df["false_report_risk"] >= 0.0) & (df["false_report_risk"] <= 1.0)).all()
        assert (df["is_synthetic"] == True).all()  # noqa: E712
        assert "occupied" not in df.columns
        assert df["source_reference"].notna().all()
