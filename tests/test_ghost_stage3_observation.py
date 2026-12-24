"""Automated tests for Mission 12 Stage 3 — Ghost Observation Engine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "ghost"


def test_stage3_observation_outputs_and_safeguards() -> None:
    a_path = OUT_DIR / "true_detection_model_results.csv"
    b_path = OUT_DIR / "false_positive_model_results.csv"
    cv_path = OUT_DIR / "observation_cv_results.csv"
    conf_path = OUT_DIR / "firmware_confounding_analysis.csv"
    if not a_path.is_file():
        pytest.skip("Run scripts/run_ghost_stage3_observation.py first.")

    a_df = pd.read_csv(a_path)
    b_df = pd.read_csv(b_path)
    cv_df = pd.read_csv(cv_path)
    conf_df = pd.read_csv(conf_path)

    # 2 specs x 3 C values = 6 configs each
    assert len(a_df) == 6
    assert len(b_df) == 6
    # Best model for each evaluated on all 5 site-grouped folds
    assert len(cv_df[cv_df["model"] == "model_a_true_detection"]) == 5
    assert len(cv_df[cv_df["model"] == "model_b_false_positive"]) == 5
    assert int(cv_df[cv_df["model"] == "model_a_true_detection"]["n_sites"].sum()) == 60
    assert int(cv_df[cv_df["model"] == "model_b_false_positive"]["n_sites"].sum()) == 60

    # Probabilities / metrics finite and bounded
    for df in (a_df, b_df):
        assert (df["brier"] >= 0.0).all() and (df["brier"] <= 1.0).all()
        assert (df["roc_auc"] > 0.50).all() and (df["roc_auc"] <= 1.0).all()
        assert (df["ece_10bin"] >= 0.0).all() and (df["ece_10bin"] <= 1.0).all()

    # Confounding table covers all 3 regions & 4 waves & both firmwares
    assert set(conf_df["region"].unique()) == {"CENTRAL", "NORTH", "SOUTH"}
    assert set(conf_df["wave"].unique()) == {"W0", "W1", "W2", "W3"}
    assert set(conf_df["firmware"].unique()) == {"F1", "F2"}

    # Report documents Integrity Check #8 and non-causal disclaimer
    rep = (OUT_DIR / "observation_model_report.md").read_text(encoding="utf-8")
    assert "EXACT MATHEMATICAL IDENTITY" in rep
    assert "NOT" in rep and "cause" in rep.lower()
