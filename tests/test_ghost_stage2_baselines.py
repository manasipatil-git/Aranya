"""Automated tests for Mission 12 Stage 2 — Detection Baselines & 5-Fold CV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "ghost"


def test_stage2_cv_folds_disjoint_and_all_60_cal_sites_represented() -> None:
    cv_path = OUT_DIR / "cross_validation_results.csv"
    res_path = OUT_DIR / "baseline_results.csv"
    if not cv_path.is_file():
        pytest.skip("Run scripts/run_ghost_stage2_baselines.py first.")

    part = pd.read_csv(OUT_DIR / "site_partition_manifest.csv")
    cal_ids = set(part[part["partition"] == "CAL"]["site_id"])
    blind_ids = set(part[part["partition"] == "BLIND"]["site_id"])

    cv = pd.read_csv(cv_path)
    res = pd.read_csv(res_path)
    assert len(res) == 5  # A, B(k2,k3,k4), C
    assert (res["is_synthetic_detector_output"] == True).all()  # noqa: E712

    for method, grp in cv.groupby("method"):
        assert len(grp) == 5, f"Expected 5 folds for {method}"
        seen: set[str] = set()
        for s_str in grp["site_ids"]:
            f_sites = set(str(s_str).split(";"))
            assert len(f_sites) == 12
            assert len(f_sites & seen) == 0, f"Site leakage across folds in {method}"
            assert len(f_sites & blind_ids) == 0, f"BLIND site leaked into {method}"
            seen |= f_sites
        assert seen == cal_ids

    # Check regional trends & monitoring files exist and contain real data
    reg = pd.read_csv(OUT_DIR / "regional_detection_trends.csv")
    assert len(reg) == 12  # 3 regions x 4 waves
    mon = pd.read_csv(OUT_DIR / "monitoring_effort_analysis.csv")
    assert {"wave", "region", "modality", "firmware", "time_of_day"}.issubset(set(mon["dimension"]))
