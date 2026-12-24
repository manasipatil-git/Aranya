"""Automated tests for Mission 12 Stage 5 — Ghost Ledger & Uncertainty Engine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "ghost"

ALLOWED_STATUSES = {
    "likely_persisting",
    "likely_local_loss",
    "silent_survivor_suspect",
    "ghost_report_suspect",
    "unresolved",
}


def test_stage5_ghost_ledger_completeness_uncertainty_and_safeguards() -> None:
    cal_p = OUT_DIR / "ghost_ledger_cal.csv"
    blind_p = OUT_DIR / "ghost_ledger_blind.csv"
    if not cal_p.is_file():
        pytest.skip("Run scripts/run_ghost_stage5_ledger.py first.")

    cal = pd.read_csv(cal_p)
    blind = pd.read_csv(blind_p)
    assert len(cal) == 2400 and len(blind) == 2400

    # No duplicate keys & zero CAL/BLIND overlap
    for df, part in ((cal, "CAL"), (blind, "BLIND")):
        assert df.duplicated(subset=["site_id", "species_id", "wave"]).sum() == 0
        assert set(df["partition"].unique()) == {part}
        assert set(df["ecological_status"].unique()).issubset(ALLOWED_STATUSES)
        assert (df["is_synthetic"] == True).all()  # noqa: E712
        assert ((df["p_present"] >= 0.0) & (df["p_present"] <= 1.0)).all()
        assert ((df["state_uncertainty"] >= 0.0) & (df["state_uncertainty"] <= 0.5001)).all()
        assert ((df["model_sensitivity"] >= 0.0) & (df["model_sensitivity"] <= 1.0)).all()
        assert ((df["estimated_miss_risk"] >= 0.0) & (df["estimated_miss_risk"] <= 1.0)).all()
        assert ((df["estimated_false_report_risk"] >= 0.0) & (df["estimated_false_report_risk"] <= 1.0)).all()
        assert df["explanation"].notna().all()
        assert "occupied" not in df.columns
        # Never claim confirmed extinction!
        bad_ext = df["explanation"].str.contains("confirmed extinction", case=False) & ~df["explanation"].str.contains("NOT confirmed extinction", case=False)
        assert not bad_ext.any()
        # Separate uncertainty columns exist
        for col in ("state_uncertainty", "parameter_uncertainty", "bootstrap_interval_lower", "bootstrap_interval_upper", "model_sensitivity", "monitoring_information"):
            assert col in df.columns

    assert len(set(cal["site_id"]) & set(blind["site_id"])) == 0
    assert (OUT_DIR / "ghost_uncertainty_summary.csv").is_file()
    assert (OUT_DIR / "ghost_status_summary.csv").is_file()
    assert (OUT_DIR / "ghost_ledger_report.md").is_file()
