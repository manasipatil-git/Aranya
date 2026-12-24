"""Automated tests for Mission 12 Stage 4 — Dynamic Occupancy & Ghost Intelligence Engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ghost.dynamic_occupancy import forward_backward_4wave

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "ghost"


def test_forward_backward_zero_effort_equals_prior_and_bounds() -> None:
    """Zero-effort waves (log_emit == 0) must return exact Markov prior, never collapse to absence."""
    psi0 = 0.60
    phi = np.array([0.80, 0.80, 0.80])
    gamma = np.array([0.10, 0.10, 0.10])
    zero = np.zeros(4)
    p = forward_backward_4wave(psi0, phi, gamma, zero, zero)
    assert p.shape == (4,)
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert p[0] == pytest.approx(0.60, abs=1e-6)
    assert p[1] == pytest.approx(0.60 * 0.80 + 0.40 * 0.10, abs=1e-6)


def test_stage4_outputs_completeness_separation_and_consistency() -> None:
    cal_path = OUT_DIR / "occupancy_estimates_cal.csv"
    blind_path = OUT_DIR / "occupancy_estimates_blind.csv"
    if not cal_path.is_file():
        pytest.skip("Run scripts/run_ghost_stage4_occupancy.py first.")

    cal = pd.read_csv(cal_path)
    blind = pd.read_csv(blind_path)
    part = pd.read_csv(OUT_DIR / "site_partition_manifest.csv")
    cal_ids = set(part[part["partition"] == "CAL"]["site_id"])
    blind_ids = set(part[part["partition"] == "BLIND"]["site_id"])

    required_cols = {
        "site_id", "species_id", "region", "wave", "partition",
        "p_present", "p_absent", "p_persist", "p_colonise", "p_local_extinction",
        "uncertainty", "model_version", "is_synthetic",
    }
    assert required_cols.issubset(set(cal.columns))
    assert required_cols.issubset(set(blind.columns))

    # Full 120 sites x 10 species x 4 waves, strictly disjoint CAL vs BLIND
    assert len(cal) == 2400 and len(blind) == 2400
    assert set(cal["site_id"]) == cal_ids
    assert set(blind["site_id"]) == blind_ids
    assert len(set(cal["site_id"]) & set(blind["site_id"])) == 0
    assert cal["species_id"].nunique() == 10 and blind["species_id"].nunique() == 10
    assert set(cal["wave"].unique()) == {"W0", "W1", "W2", "W3"}
    assert set(blind["wave"].unique()) == {"W0", "W1", "W2", "W3"}
    assert (cal["is_synthetic"] == True).all() and (blind["is_synthetic"] == True).all()  # noqa: E712

    # Internal probability consistency
    for df in (cal, blind):
        assert ((df["p_present"] >= 0.0) & (df["p_present"] <= 1.0)).all()
        assert np.allclose(df["p_present"] + df["p_absent"], 1.0, atol=1e-4)
        w13 = df[df["wave"] != "W0"]
        assert np.allclose(w13["p_persist"] + w13["p_local_extinction"], 1.0, atol=1e-4)
        assert ((df["uncertainty"] >= 0.0) & (df["uncertainty"] <= 0.5001)).all()
        assert "occupied" not in df.columns

    # Regional trends never expose BLIND true occupancy
    reg = pd.read_csv(OUT_DIR / "regional_occupancy_trends.csv")
    assert reg[reg["partition"] == "BLIND_ESTIMATE_ONLY"]["true_occupancy_rate"].isna().all()
