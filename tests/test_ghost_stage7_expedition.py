"""Automated acceptance tests for Mission 12 Stage 7 — Ghost Expedition Planner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ghost.field_verification_model import (
    VERIFICATION_SCENARIOS,
    binary_entropy_bits,
    compute_field_verification_eig,
    evaluate_species_site_pair,
)
from src.ghost.ghost_expedition import BUDGET_LIMIT, MIN_SITES_PER_REGION, solve_expedition_milp

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "ghost"


def test_field_verification_eig_invariants() -> None:
    # 1. Certain prior (0 or 1) -> EIG = 0
    assert compute_field_verification_eig(0.0, 0.85, 0.02, 3)["eig_current_presence_bits"] == 0.0
    assert compute_field_verification_eig(1.0, 0.85, 0.02, 3)["eig_current_presence_bits"] == 0.0
    # 2. Zero visits -> EIG = 0
    assert compute_field_verification_eig(0.5, 0.85, 0.02, 0)["eig_current_presence_bits"] == 0.0
    # 3. Uninformative verifier (p_det == p_fp) -> EIG = 0
    assert compute_field_verification_eig(0.5, 0.3, 0.3, 3)["eig_current_presence_bits"] == pytest.approx(0.0, abs=1e-6)
    # 4. EIG bounded by prior entropy and increases with better accuracy & more visits
    e_cons = compute_field_verification_eig(0.5, 0.70, 0.05, 2)["eig_current_presence_bits"]
    e_mod = compute_field_verification_eig(0.5, 0.85, 0.02, 3)["eig_current_presence_bits"]
    e_hi = compute_field_verification_eig(0.5, 0.95, 0.005, 3)["eig_current_presence_bits"]
    assert 0.0 < e_cons < e_mod < e_hi <= binary_entropy_bits(0.5)
    # 5. Historical distinction preserved & assumption flag set
    pair = evaluate_species_site_pair(0.4, 0.9, [0.9, 0.8, 0.6], VERIFICATION_SCENARIOS["moderate"])
    assert pair["verification_params_are_assumed"] is True
    assert pair["eig_current_presence_bits"] > 0.0
    assert pair["indirect_local_loss_ev_bits"] <= pair["eig_current_presence_bits"]
    assert pair["historical_occ_entropy_w0_w2_bits"] > 0.0


def test_milp_infeasibility_raises_explicitly() -> None:
    tiny = pd.DataFrame(
        {
            "site_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
            "region": ["CENTRAL", "CENTRAL", "NORTH", "NORTH", "SOUTH", "SOUTH"],
            "audit_cost": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            "objective_value": [1.0, 2.0, 1.5, 2.5, 1.2, 1.8],
        }
    )
    with pytest.raises(ValueError, match="Infeasible"):
        solve_expedition_milp(tiny, budget=30.0, min_per_region=2)


def test_stage7_outputs_constraints_isolation_and_optimality() -> None:
    plan_p = OUT_DIR / "ghost_expedition_plan.csv"
    score_p = OUT_DIR / "ghost_expedition_site_scores.csv"
    sens_p = OUT_DIR / "ghost_expedition_sensitivity.csv"
    comp_p = OUT_DIR / "ghost_expedition_baseline_comparison.csv"
    if not plan_p.is_file():
        pytest.skip("Run scripts/run_ghost_stage7_expedition.py first.")

    plan = pd.read_csv(plan_p)
    scores = pd.read_csv(score_p)
    sens = pd.read_csv(sens_p)
    comp = pd.read_csv(comp_p)

    # All 120 sites scored, zero overlap between CAL and BLIND
    assert len(scores) == 120
    cal_s = set(scores[scores["partition"] == "CAL"]["site_id"])
    blind_s = set(scores[scores["partition"] == "BLIND"]["site_id"])
    assert len(cal_s) == 60 and len(blind_s) == 60 and len(cal_s & blind_s) == 0

    for part in ("CAL", "BLIND"):
        pp = plan[plan["partition"] == part]
        assert pp["site_id"].nunique() == len(pp)  # no duplicate selected sites
        assert float(pp["audit_cost"].sum()) <= BUDGET_LIMIT + 1e-9
        for reg in ("CENTRAL", "NORTH", "SOUTH"):
            assert int((pp["region"] == reg).sum()) >= MIN_SITES_PER_REGION
        assert (pp["verification_params_are_assumed"] == True).all()  # noqa: E712
        assert (pp["is_synthetic"] == True).all()  # noqa: E712
        assert pp["source_reference"].notna().all()
        assert "occupied" not in pp.columns

        # Optimised MILP must achieve >= every heuristic/random baseline on primary objective
        cc = comp[comp["partition"] == part]
        opt_row = cc[cc["strategy"] == "D_ghost_expedition_milp_optimised"].iloc[0]
        assert opt_row["total_eig_current_bits"] >= cc["total_eig_current_bits"].max() - 1e-6

        # All sensitivity scenarios obey constraints
        ss = sens[sens["partition"] == part]
        assert len(ss) == 10
        assert (ss["total_cost"] <= BUDGET_LIMIT + 1e-9).all()
        assert (ss["central_sites"] >= MIN_SITES_PER_REGION).all()
        assert (ss["north_sites"] >= MIN_SITES_PER_REGION).all()
        assert (ss["south_sites"] >= MIN_SITES_PER_REGION).all()
