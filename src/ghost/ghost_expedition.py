"""Mission 12 Stage 7 — Ghost Expedition Planner (Exact MILP Field Optimisation).

Official constraints (applied strictly and identically inside each partition CAL / BLIND):
  - Total field-verification budget <= 30 resource units (shared site-level `audit_cost`
    from `sites.csv`, covering all 10 species assessed during the visit — NEVER multiplied
    by species count).
  - Minimum 2 selected sites per region (`CENTRAL`, `NORTH`, `SOUTH`).
  - Each site selected at most once (`x_i in {0, 1}`).

Uses `scipy.optimize.milp` (exact HiGHS integer linear programming). Raises `ValueError`
explicitly if constraints are infeasible — never silently relaxes constraints.
NEVER accesses BLIND occupancy labels. NEVER claims confirmed historical extinction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .field_verification_model import (
    VERIFICATION_SCENARIOS,
    FieldVerificationScenario,
    evaluate_species_site_pair,
)

BUDGET_LIMIT = 30.0
MIN_SITES_PER_REGION = 2
REGIONS = ("CENTRAL", "NORTH", "SOUTH")
RANDOM_TRIALS = 500
SEED = 42


def _check_feasibility(costs: np.ndarray, regions: np.ndarray, budget: float, min_per_region: int) -> None:
    min_total = 0.0
    for reg in REGIONS:
        rc = np.sort(costs[regions == reg])
        if len(rc) < min_per_region:
            raise ValueError(
                f"Infeasible: region '{reg}' has only {len(rc)} site(s), fewer than required {min_per_region}."
            )
        min_total += float(np.sum(rc[:min_per_region]))
    if min_total > budget + 1e-9:
        raise ValueError(
            f"Infeasible: minimum cost for >= {min_per_region} sites/region is {min_total:.2f}, "
            f"exceeding budget {budget:.2f}."
        )


def solve_expedition_milp(
    site_df: pd.DataFrame,
    objective_col: str = "objective_value",
    cost_col: str = "audit_cost",
    budget: float = BUDGET_LIMIT,
    min_per_region: int = MIN_SITES_PER_REGION,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact binary integer linear program maximising sum(obj_i * x_i)."""
    df = site_df.sort_values("site_id").reset_index(drop=True)
    n = len(df)
    costs = df[cost_col].to_numpy(dtype=np.float64)
    objs = df[objective_col].to_numpy(dtype=np.float64)
    regs = df["region"].to_numpy()
    _check_feasibility(costs, regs, budget, min_per_region)

    # Constraint rows: [budget <= budget] + [region_count >= min_per_region for each region]
    a_rows = [costs]
    lb = [-np.inf]
    ub = [budget]
    for reg in REGIONS:
        a_rows.append((regs == reg).astype(np.float64))
        lb.append(float(min_per_region))
        ub.append(np.inf)

    res = milp(
        c=-objs,  # milp minimises
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(lb=np.zeros(n), ub=np.ones(n)),
        constraints=LinearConstraint(np.vstack(a_rows), lb=lb, ub=ub),
    )
    if not res.success or res.x is None:
        raise ValueError(f"MILP failed to find optimal feasible solution: {res.message}")

    selected = np.rint(res.x).astype(int)
    # Exact constraint verification
    total_cost = float(np.sum(costs * selected))
    assert total_cost <= budget + 1e-9, f"Budget violated: {total_cost} > {budget}"
    for reg in REGIONS:
        assert int(np.sum(selected[regs == reg])) >= min_per_region, f"Regional min violated: {reg}"

    return selected, {
        "status": "optimal",
        "solver": "scipy.optimize.milp (HiGHS)",
        "total_cost": round(total_cost, 4),
        "remaining_budget": round(budget - total_cost, 4),
        "n_selected": int(np.sum(selected)),
        "objective_total": round(float(np.sum(objs * selected)), 6),
    }


def _select_greedy_ordered(
    df: pd.DataFrame,
    order_indices: list[int],
    cost_col: str = "audit_cost",
    budget: float = BUDGET_LIMIT,
    min_per_region: int = MIN_SITES_PER_REGION,
) -> np.ndarray:
    """Two-phase greedy feasible selector: satisfy >=2/region first, then fill by order."""
    costs = df[cost_col].to_numpy(dtype=np.float64)
    regs = df["region"].to_numpy()
    _check_feasibility(costs, regs, budget, min_per_region)
    n = len(df)
    sel = np.zeros(n, dtype=int)
    rem = budget

    # Phase 1: satisfy regional minimums in order (reserving min cost for unfulfilled regions)
    for reg in REGIONS:
        reg_candidates = [i for i in order_indices if regs[i] == reg and sel[i] == 0]
        picked = 0
        for idx in reg_candidates:
            if picked >= min_per_region:
                break
            # Compute reserve needed for remaining regions
            reserve = 0.0
            for other in REGIONS:
                if other == reg:
                    need = min_per_region - picked - 1
                else:
                    need = max(0, min_per_region - int(np.sum(sel[regs == other])))
                if need > 0:
                    avail = np.sort(costs[(regs == other) & (sel == 0) & (np.arange(n) != idx)])
                    reserve += float(np.sum(avail[:need]))
            if costs[idx] + reserve <= rem + 1e-9:
                sel[idx] = 1
                rem -= costs[idx]
                picked += 1

    # Phase 2: fill remaining budget in order
    for idx in order_indices:
        if sel[idx] == 0 and costs[idx] <= rem + 1e-9:
            sel[idx] = 1
            rem -= costs[idx]

    return sel


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.sum((a == 1) & (b == 1)))
    union = int(np.sum((a == 1) | (b == 1)))
    return float(inter / union) if union > 0 else 1.0


def _evaluate_selection(
    df: pd.DataFrame,
    sel: np.ndarray,
    opt_sel: np.ndarray,
    strategy_name: str,
    pair_eig_map: dict[str, np.ndarray],
    budget: float = BUDGET_LIMIT,
) -> dict[str, Any]:
    sub = df[sel == 1]
    total_cost = float(sub["audit_cost"].sum())
    total_eig = float(sub["site_eig_current_bits"].sum())
    total_obj = float(sub["objective_value"].sum())
    # Count species where at least one selected site provides >= 0.05 bit direct EIG
    sel_ids = sub["site_id"].tolist()
    sp_max_eig = np.zeros(10, dtype=np.float64)
    for sid in sel_ids:
        sp_max_eig = np.maximum(sp_max_eig, pair_eig_map[sid])
    return {
        "strategy": strategy_name,
        "n_sites_selected": int(len(sub)),
        "total_cost": round(total_cost, 2),
        "remaining_budget": round(budget - total_cost, 2),
        "central_sites": int((sub["region"] == "CENTRAL").sum()),
        "north_sites": int((sub["region"] == "NORTH").sum()),
        "south_sites": int((sub["region"] == "SOUTH").sum()),
        "total_eig_current_bits": round(total_eig, 4),
        "eig_per_cost_unit": round(total_eig / max(total_cost, 1e-9), 4),
        "weighted_objective": round(total_obj, 4),
        "species_covered_ge_0_05_bit": int(np.sum(sp_max_eig >= 0.05)),
        "mean_param_uncertainty_selected": round(float(sub["mean_param_uncertainty_w3"].mean()), 4),
        "mean_ssi_selected": round(float(sub["mean_ssi_w3"].mean()), 4),
        "mean_hist_entropy_w0_w2": round(float(sub["mean_hist_entropy_w0_w2_bits"].mean()), 4),
        "jaccard_vs_optimised": round(_jaccard(sel, opt_sel), 4),
    }


def build_site_scores(
    ledger_df: pd.DataFrame,
    ssi_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    species_df: pd.DataFrame,
    scenario: FieldVerificationScenario,
    conservation_mode: str = "neutral",
    cost_override: dict[str, float] | None = None,
    lambda_param: float = 0.0,
    lambda_loss: float = 0.0,
    lambda_sens: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Aggregate species-level W3/W0–W2 evidence to site level without double-counting."""
    sp_map = species_df.set_index("species_id")
    mean_cw = float(species_df["conservation_weight"].mean())

    w3 = ledger_df[ledger_df["wave"] == "W3"].merge(
        ssi_df[ssi_df["wave"] == "W3"][["site_id", "species_id", "ssi", "miss_risk", "false_report_risk"]],
        on=["site_id", "species_id"],
        how="left",
    )
    w0_map = ledger_df[ledger_df["wave"] == "W0"].set_index(["site_id", "species_id"])["p_present"].to_dict()
    hist_map = (
        ledger_df[ledger_df["wave"].isin(["W0", "W1", "W2"])]
        .groupby(["site_id", "species_id"])["p_present"]
        .apply(list)
        .to_dict()
    )

    pair_rows: list[dict[str, Any]] = []
    for r in w3.sort_values(["site_id", "species_id"]).itertuples():
        sp_id = str(r.species_id)
        si_id = str(r.site_id)
        p_w3 = float(r.p_present)
        p_w0 = float(w0_map.get((si_id, sp_id), p_w3))
        hist_ps = hist_map.get((si_id, sp_id), [p_w3])
        a_suit = float(sp_map.loc[sp_id, "audio_suitability"])
        c_suit = float(sp_map.loc[sp_id, "camera_suitability"])
        ev = evaluate_species_site_pair(p_w3, p_w0, hist_ps, scenario, a_suit, c_suit)

        raw_cw = float(sp_map.loc[sp_id, "conservation_weight"])
        if conservation_mode == "neutral":
            cw = 1.0
        elif conservation_mode == "supplied_species_weight":
            cw = raw_cw / mean_cw  # mean = 1.0 so scale stays comparable to bits
        else:
            raise ValueError(f"Unknown conservation_mode: {conservation_mode}")

        param_sd = float(r.parameter_uncertainty)
        mod_sens = float(r.model_sensitivity)
        ind_loss = float(ev["indirect_local_loss_ev_bits"])
        eig_curr = float(ev["eig_current_presence_bits"])
        pair_obj = cw * (eig_curr + lambda_param * param_sd + lambda_loss * ind_loss + lambda_sens * mod_sens)

        pair_rows.append(
            {
                "site_id": si_id,
                "species_id": sp_id,
                "region": str(r.region),
                "partition": str(r.partition),
                "p_w3": p_w3,
                "p_w0": p_w0,
                "ecological_status": str(r.ecological_status),
                "param_sd": param_sd,
                "model_sens": mod_sens,
                "ssi_w3": float(r.ssi),
                "cw_norm": cw,
                "raw_cw": raw_cw,
                "pair_obj": pair_obj,
                **ev,
            }
        )

    pdf = pd.DataFrame(pair_rows)
    site_meta = sites_df.set_index("site_id")
    site_rows: list[dict[str, Any]] = []
    pair_eig_map: dict[str, np.ndarray] = {}

    for sid, g in pdf.groupby("site_id", sort=True):
        g_sorted = g.sort_values("species_id")
        pair_eig_map[str(sid)] = g_sorted["eig_current_presence_bits"].to_numpy(dtype=np.float64)
        base_cost = float(site_meta.loc[sid, "audit_cost"])
        cost = float(cost_override[str(sid)]) if (cost_override and str(sid) in cost_override) else base_cost

        top3 = g.sort_values(["pair_obj", "eig_current_presence_bits"], ascending=False).head(3)
        main_sp = ";".join(f"{rr.species_id}({rr.eig_current_presence_bits:.2f}b)" for rr in top3.itertuples())
        n_loss_suspect = int((g["ecological_status"] == "likely_local_loss").sum())
        n_ghost_suspect = int((g["ecological_status"] == "ghost_report_suspect").sum())
        n_silent_suspect = int((g["ecological_status"] == "silent_survivor_suspect").sum())
        n_unresolved = int((g["ecological_status"] == "unresolved").sum())
        tot_eig = float(g["eig_current_presence_bits"].sum())
        tot_obj = float(g["pair_obj"].sum())
        tot_ind_loss = float(g["indirect_local_loss_ev_bits"].sum())

        explanation = (
            f"Shared-cost visit (cost={cost:.0f}, covers 10 species) yields {tot_eig:.2f} bits direct W3 EIG "
            f"({tot_eig / max(cost, 1e-9):.2f} bits/unit); indirect loss relevance={tot_ind_loss:.2f} bits "
            f"(cannot directly verify W0–W2); W3 status counts: {n_unresolved} unresolved, "
            f"{n_silent_suspect} silent-survivor suspect, {n_ghost_suspect} ghost-report suspect, "
            f"{n_loss_suspect} likely-local-loss; mean W3 SSI={g['ssi_w3'].mean():.2f}."
        )

        site_rows.append(
            {
                "site_id": str(sid),
                "region": str(g["region"].iloc[0]),
                "partition": str(g["partition"].iloc[0]),
                "supplied_audit_cost": base_cost,
                "audit_cost": cost,
                "elevation_m": float(site_meta.loc[sid, "elevation_m"]),
                "initial_isolation": float(site_meta.loc[sid, "initial_isolation"]),
                "site_eig_current_bits": round(tot_eig, 6),
                "site_prior_entropy_w3_bits": round(float(g["prior_entropy_w3_bits"].sum()), 6),
                "mean_prior_entropy_w3_bits": round(float(g["prior_entropy_w3_bits"].mean()), 6),
                "site_indirect_loss_ev_bits": round(tot_ind_loss, 6),
                "mean_hist_entropy_w0_w2_bits": round(float(g["historical_occ_entropy_w0_w2_bits"].mean()), 6),
                "mean_param_uncertainty_w3": round(float(g["param_sd"].mean()), 6),
                "mean_model_sensitivity_w3": round(float(g["model_sens"].mean()), 6),
                "mean_ssi_w3": round(float(g["ssi_w3"].mean()), 6),
                "n_loss_suspect_species": n_loss_suspect,
                "n_ghost_suspect_species": n_ghost_suspect,
                "n_silent_suspect_species": n_silent_suspect,
                "n_unresolved_species": n_unresolved,
                "conservation_mode": conservation_mode,
                "verification_scenario": scenario.name,
                "verification_params_are_assumed": scenario.is_assumption,
                "objective_value": round(tot_obj, 6),
                "eig_per_cost_unit": round(tot_eig / max(cost, 1e-9), 6),
                "objective_per_cost_unit": round(tot_obj / max(cost, 1e-9), 6),
                "main_species_of_interest": main_sp,
                "source_reference": f"stage5:ghost_ledger_{str(g['partition'].iloc[0]).lower()}.csv#{sid}|W3;stage6:sensor_shadow_{str(g['partition'].iloc[0]).lower()}.csv#{sid}|W3",
                "is_synthetic": True,
                "explanation": explanation,
            }
        )

    return pd.DataFrame(site_rows).sort_values("site_id").reset_index(drop=True), pair_eig_map


def _run_partition_expedition(
    part_label: str,
    ledger_df: pd.DataFrame,
    ssi_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    species_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    # Primary production configuration: neutral conservation weights (scientific info only),
    # moderate assumed verification accuracy, zero double-counting of correlated uncertainties.
    base_scen = VERIFICATION_SCENARIOS["moderate"]
    scores_df, pair_eig_map = build_site_scores(
        ledger_df, ssi_df, sites_df, species_df, base_scen, conservation_mode="neutral"
    )

    opt_sel, opt_meta = solve_expedition_milp(scores_df)

    # 4-way baseline comparison under IDENTICAL constraints (budget <= 30, >= 2/region)
    rng = np.random.default_rng(SEED)
    rand_rows = []
    n_sites = len(scores_df)
    for _ in range(RANDOM_TRIALS):
        order = rng.permutation(n_sites).tolist()
        rsel = _select_greedy_ordered(scores_df, order)
        rand_rows.append(_evaluate_selection(scores_df, rsel, opt_sel, "random", pair_eig_map))
    rand_df = pd.DataFrame(rand_rows)
    rand_summary = {
        "strategy": f"A_random_feasible_mean_{RANDOM_TRIALS}_trials_seed{SEED}",
        "n_sites_selected": round(float(rand_df["n_sites_selected"].mean()), 2),
        "total_cost": round(float(rand_df["total_cost"].mean()), 2),
        "remaining_budget": round(float(rand_df["remaining_budget"].mean()), 2),
        "central_sites": round(float(rand_df["central_sites"].mean()), 2),
        "north_sites": round(float(rand_df["north_sites"].mean()), 2),
        "south_sites": round(float(rand_df["south_sites"].mean()), 2),
        "total_eig_current_bits": round(float(rand_df["total_eig_current_bits"].mean()), 4),
        "eig_per_cost_unit": round(float(rand_df["eig_per_cost_unit"].mean()), 4),
        "weighted_objective": round(float(rand_df["weighted_objective"].mean()), 4),
        "species_covered_ge_0_05_bit": round(float(rand_df["species_covered_ge_0_05_bit"].mean()), 2),
        "mean_param_uncertainty_selected": round(float(rand_df["mean_param_uncertainty_selected"].mean()), 4),
        "mean_ssi_selected": round(float(rand_df["mean_ssi_selected"].mean()), 4),
        "mean_hist_entropy_w0_w2": round(float(rand_df["mean_hist_entropy_w0_w2"].mean()), 4),
        "jaccard_vs_optimised": round(float(rand_df["jaccard_vs_optimised"].mean()), 4),
        "eig_sd": round(float(rand_df["total_eig_current_bits"].std(ddof=1)), 4),
        "eig_min": round(float(rand_df["total_eig_current_bits"].min()), 4),
        "eig_max": round(float(rand_df["total_eig_current_bits"].max()), 4),
        "eig_p95": round(float(rand_df["total_eig_current_bits"].quantile(0.95)), 4),
    }

    cheap_order = scores_df.sort_values(["audit_cost", "site_id"]).index.tolist()
    cheap_sel = _select_greedy_ordered(scores_df, cheap_order)
    unc_order = scores_df.sort_values(["mean_prior_entropy_w3_bits", "site_id"], ascending=[False, True]).index.tolist()
    unc_sel = _select_greedy_ordered(scores_df, unc_order)

    comp_rows = [
        rand_summary,
        {**_evaluate_selection(scores_df, cheap_sel, opt_sel, "B_cheapest_first", pair_eig_map), "eig_sd": np.nan, "eig_min": np.nan, "eig_max": np.nan, "eig_p95": np.nan},
        {**_evaluate_selection(scores_df, unc_sel, opt_sel, "C_highest_uncertainty_first", pair_eig_map), "eig_sd": np.nan, "eig_min": np.nan, "eig_max": np.nan, "eig_p95": np.nan},
        {**_evaluate_selection(scores_df, opt_sel, opt_sel, "D_ghost_expedition_milp_optimised", pair_eig_map), "eig_sd": np.nan, "eig_min": np.nan, "eig_max": np.nan, "eig_p95": np.nan},
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.insert(0, "partition", part_label)

    # Sensitivity analysis (10 explicit scenarios spanning accuracy, conservation, cost, uncertainty weights)
    iso_cost = {
        str(r.site_id): float(r.audit_cost) + (1.0 if float(r.initial_isolation) > 0.70 else 0.0)
        for r in sites_df.itertuples()
    }
    unif_cost = {str(r.site_id): 2.0 for r in sites_df.itertuples()}
    disc_cost = {str(r.site_id): float(max(1.0, round(float(r.audit_cost) * 0.8))) for r in sites_df.itertuples()}

    sens_specs = [
        ("acc_conservative", "conservative", "neutral", None, 0.0, 0.0, 0.0),
        ("acc_moderate_baseline", "moderate", "neutral", None, 0.0, 0.0, 0.0),
        ("acc_high_confidence", "high_confidence", "neutral", None, 0.0, 0.0, 0.0),
        ("acc_species_difficulty_scaled", "species_difficulty_scaled", "neutral", None, 0.0, 0.0, 0.0),
        ("cons_supplied_species_weight", "moderate", "supplied_species_weight", None, 0.0, 0.0, 0.0),
        ("cost_uniform_2", "moderate", "neutral", unif_cost, 0.0, 0.0, 0.0),
        ("cost_isolation_surcharge", "moderate", "neutral", iso_cost, 0.0, 0.0, 0.0),
        ("cost_minus_20pct_floor1", "moderate", "neutral", disc_cost, 0.0, 0.0, 0.0),
        ("weights_multi_criteria_unc", "moderate", "neutral", None, 0.5, 0.5, 0.5),
        ("weights_cons_plus_multi", "moderate", "supplied_species_weight", None, 0.5, 0.5, 0.5),
    ]

    sens_rows: list[dict[str, Any]] = []
    sel_matrix = np.zeros((len(sens_specs), len(scores_df)), dtype=int)
    for idx_s, (sname, vname, cmode, cmap, lp, ll, ls) in enumerate(sens_specs):
        sdf, smap = build_site_scores(
            ledger_df, ssi_df, sites_df, species_df, VERIFICATION_SCENARIOS[vname],
            conservation_mode=cmode, cost_override=cmap,
            lambda_param=lp, lambda_loss=ll, lambda_sens=ls,
        )
        ssel, smeta = solve_expedition_milp(sdf)
        sel_matrix[idx_s] = ssel
        ev = _evaluate_selection(sdf, ssel, opt_sel, sname, smap)
        sens_rows.append(
            {
                "partition": part_label,
                "sensitivity_scenario": sname,
                "verification_scenario": vname,
                "conservation_mode": cmode,
                "cost_assumption": "supplied" if cmap is None else sname,
                "lambda_param": lp,
                "lambda_loss": ll,
                "lambda_sens": ls,
                "n_sites_selected": ev["n_sites_selected"],
                "total_cost": ev["total_cost"],
                "remaining_budget": ev["remaining_budget"],
                "central_sites": ev["central_sites"],
                "north_sites": ev["north_sites"],
                "south_sites": ev["south_sites"],
                "total_eig_current_bits": ev["total_eig_current_bits"],
                "eig_per_cost_unit": ev["eig_per_cost_unit"],
                "weighted_objective": ev["weighted_objective"],
                "jaccard_vs_baseline_opt": ev["jaccard_vs_optimised"],
                "selected_site_ids": ";".join(sdf[ssel == 1]["site_id"].tolist()),
            }
        )
    sens_df = pd.DataFrame(sens_rows)

    # Robustness tally per site across all 10 sensitivity scenarios
    freq = sel_matrix.mean(axis=0)
    scores_df["selected_in_baseline_plan"] = opt_sel.astype(bool)
    scores_df["sensitivity_selection_rate"] = np.round(freq, 3)
    scores_df["robustness_tier"] = [
        "robust_candidate" if f >= 0.75 else ("moderate_robustness" if f >= 0.50 else "scenario_specific")
        for f in freq
    ]

    plan_df = scores_df[scores_df["selected_in_baseline_plan"]].copy()
    plan_df = plan_df.sort_values(["region", "eig_per_cost_unit"], ascending=[True, False]).reset_index(drop=True)
    plan_df["budget_limit"] = BUDGET_LIMIT
    plan_df["remaining_budget"] = opt_meta["remaining_budget"]

    meta = {
        **opt_meta,
        "total_eig_current_bits": round(float(plan_df["site_eig_current_bits"].sum()), 4),
        "n_robust_candidates": int((scores_df["robustness_tier"] == "robust_candidate").sum()),
        "n_robust_in_plan": int((plan_df["robustness_tier"] == "robust_candidate").sum()),
    }
    return plan_df, scores_df, sens_df, comp_df, meta


def run_stage7_expedition_planner(ghost_out_dir: Path, raw_dir: Path) -> dict[str, Any]:
    part_df = pd.read_csv(ghost_out_dir / "site_partition_manifest.csv")
    cal_sites = set(part_df[part_df["partition"] == "CAL"]["site_id"])
    blind_sites = set(part_df[part_df["partition"] == "BLIND"]["site_id"])
    assert len(cal_sites) == 60 and len(blind_sites) == 60 and not (cal_sites & blind_sites)

    sites_df = pd.read_csv(raw_dir / "sites.csv")
    sites_df["site_id"] = sites_df["site_id"].str.strip().str.upper()
    sites_df["region"] = sites_df["region"].str.strip().str.upper()
    species_df = pd.read_csv(raw_dir / "species.csv")
    species_df["species_id"] = species_df["species_id"].str.strip().str.upper()

    # Load frozen Stage 5.2 (B=200) ledger and Stage 6 SSI — ZERO BLIND occupancy labels!
    led_cal = pd.read_csv(ghost_out_dir / "ghost_ledger_cal.csv")
    led_blind = pd.read_csv(ghost_out_dir / "ghost_ledger_blind.csv")
    ssi_cal = pd.read_csv(ghost_out_dir / "sensor_shadow_cal.csv")
    ssi_blind = pd.read_csv(ghost_out_dir / "sensor_shadow_blind.csv")
    assert set(led_cal["site_id"]) == cal_sites and set(led_blind["site_id"]) == blind_sites
    assert "occupied" not in led_blind.columns and "occupied" not in ssi_blind.columns

    p_cal, sc_cal, se_cal, co_cal, m_cal = _run_partition_expedition("CAL", led_cal, ssi_cal, sites_df, species_df)
    p_blind, sc_blind, se_blind, co_blind, m_blind = _run_partition_expedition("BLIND", led_blind, ssi_blind, sites_df, species_df)

    plan_all = pd.concat([p_cal, p_blind], ignore_index=True)
    scores_all = pd.concat([sc_cal, sc_blind], ignore_index=True)
    sens_all = pd.concat([se_cal, se_blind], ignore_index=True)
    comp_all = pd.concat([co_cal, co_blind], ignore_index=True)

    plan_all.to_csv(ghost_out_dir / "ghost_expedition_plan.csv", index=False)
    scores_all.to_csv(ghost_out_dir / "ghost_expedition_site_scores.csv", index=False)
    sens_all.to_csv(ghost_out_dir / "ghost_expedition_sensitivity.csv", index=False)
    comp_all.to_csv(ghost_out_dir / "ghost_expedition_baseline_comparison.csv", index=False)

    # Render report
    def _plan_table(pdf: pd.DataFrame) -> str:
        return "\n".join(
            f"| `{r.site_id}` | `{r.region}` | {r.audit_cost:.0f} | **{r.site_eig_current_bits:.2f}** | {r.eig_per_cost_unit:.2f} | {r.site_indirect_loss_ev_bits:.2f} | {r.mean_ssi_w3:.2f} | `{r.robustness_tier}` ({r.sensitivity_selection_rate:.0%}) | {r.main_species_of_interest} |"
            for r in pdf.itertuples()
        )

    def _comp_table(cdf: pd.DataFrame) -> str:
        return "\n".join(
            f"| `{r.strategy}` | {r.n_sites_selected} | {r.total_cost} | {r.central_sites}/{r.north_sites}/{r.south_sites} | **{r.total_eig_current_bits:.2f}** | {r.eig_per_cost_unit:.3f} | {r.species_covered_ge_0_05_bit} | {r.jaccard_vs_optimised:.2f} |"
            for r in cdf.itertuples()
        )

    def _sens_table(sdf: pd.DataFrame) -> str:
        return "\n".join(
            f"| `{r.sensitivity_scenario}` | {r.n_sites_selected} | {r.total_cost:.0f} | {r.central_sites}/{r.north_sites}/{r.south_sites} | {r.total_eig_current_bits:.2f} | {r.eig_per_cost_unit:.3f} | {r.jaccard_vs_baseline_opt:.2f} |"
            for r in sdf.itertuples()
        )

    cal_rob = sc_cal[sc_cal["robustness_tier"] == "robust_candidate"].sort_values("sensitivity_selection_rate", ascending=False)["site_id"].tolist()
    blind_rob = sc_blind[sc_blind["robustness_tier"] == "robust_candidate"].sort_values("sensitivity_selection_rate", ascending=False)["site_id"].tolist()

    rand_cal = co_cal.iloc[0]
    rand_blind = co_blind.iloc[0]

    md = f"""# ARANYA Mission 12 — Stage 7 Ghost Expedition Planner Report

- **Optimiser:** Exact binary integer linear programming (`scipy.optimize.milp`, HiGHS).
- **Upstream inputs:** Frozen Stage 4/5.2 Ghost Ledger (`B=200`, `seed=42`) + frozen Stage 6 Sensor Shadow Index (`4,800/4,800` exact) + supplied `sites.csv::audit_cost` and `species.csv::conservation_weight`.
- **Official constraints (enforced identically within each partition):**
  - Total budget **`<= 30` resource units** (shared site-level cost covering all 10 species — never multiplied by species count).
  - Minimum **`2` selected sites per region** (`CENTRAL`, `NORTH`, `SOUTH`).
  - Each site selected at most once (`x_i in {{0, 1}}`).
- **BLIND occupancy labels accessed?** **`False`** (`0` tuning or evaluation against BLIND ground truth).
- **Synthetic detector outputs tagged?** **`True`** (`is_synthetic = True`).

## 1. Objective Function & Field-Verification Assumptions

### Primary Production Objective (Neutral Scientific Information)
$$\\max_{{x \\in \\{{0,1\\}}^N}} \\sum_{{i=1}}^{{N}} x_i \\sum_{{s=1}}^{{10}} \\text{{EIG}}_{{\\text{{curr}}}}(i, s) \\qquad \\text{{s.t.}} \\quad \\sum_i \\text{{audit\\_cost}}_i x_i \\le 30,\\; \\sum_{{i \\in r}} x_i \\ge 2 \\;\\forall r$$

- Uses **neutral conservation weights (`w_s = 1`)** in the primary plan so scientific evidence is cleanly separated from conservation preference; supplied `species.csv::conservation_weight` (`1..4`, mean-normalised to `1.0`) is evaluated explicitly in sensitivity analysis (`cons_supplied_species_weight`).
- Avoids double-counting correlated uncertainty metrics (parameter SD, model sensitivity, and SSI are reported separately and tested only in explicit multi-criteria sensitivity scenarios).

### Field-Verification Assumptions (`is_assumption = True` — NOT Measured Ecological Facts)
| Scenario | Visits (`V`) | Assumed `p_det` | Assumed `p_fp` | Notes |
| --- | ---: | ---: | ---: | --- |
| `conservative` | `2` | `0.70` | `0.050` | Rapid/difficult field survey |
| **`moderate` (default)** | **`3`** | **`0.85`** | **`0.020`** | Structured field verification protocol |
| `high_confidence` | `3` | `0.95` | `0.005` | Intensive expert verification |
| `species_difficulty_scaled` | `3` | `[0.55, 0.95]` | `0.020` | Scaled from `max(audio_suit, camera_suit)` (assumption) |

### Crucial Historical Distinction (What Field Visits Can & Cannot Establish)
- **Can directly inform:** Current (`W3` / present-day) species presence (`eig_current_presence_bits`).
- **Indirect evidence only:** `indirect_local_loss_ev_bits` = `max(0, p_W0 - p_W3) * eig_current_presence_bits`.
- **CANNOT directly verify:** Whether a species occupied a site in `W0`, `W1`, or `W2`, or whether a past dip represents confirmed historical persistence or **confirmed extinction**.

## 2. Selected Expedition Plans (`budget <= 30`, `>= 2` Sites per Region)

### `CAL` Partition — `{m_cal['n_selected']}` Sites · Cost `{m_cal['total_cost']:.0f}/30` (Remaining: `{m_cal['remaining_budget']:.0f}`) · Total Direct `W3` EIG: **`{m_cal['total_eig_current_bits']:.2f}` bits**
| Site | Region | Cost | Direct EIG (bits) | EIG/Unit | Indirect Loss (bits) | Mean `W3` SSI | Robustness (10 Scen.) | Top 3 Species of Interest |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
{_plan_table(p_cal)}

### `BLIND` Partition (Frozen Optimiser, Zero Labels Touched) — `{m_blind['n_selected']}` Sites · Cost `{m_blind['total_cost']:.0f}/30` (Remaining: `{m_blind['remaining_budget']:.0f}`) · Total Direct `W3` EIG: **`{m_blind['total_eig_current_bits']:.2f}` bits**
| Site | Region | Cost | Direct EIG (bits) | EIG/Unit | Indirect Loss (bits) | Mean `W3` SSI | Robustness (10 Scen.) | Top 3 Species of Interest |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
{_plan_table(p_blind)}

## 3. Baseline Comparison (Identical Constraints, `{RANDOM_TRIALS}` Random Trials, `seed={SEED}`)

### `CAL` Partition *(Random EIG SD={rand_cal['eig_sd']:.2f}, min={rand_cal['eig_min']:.2f}, max={rand_cal['eig_max']:.2f}, p95={rand_cal['eig_p95']:.2f})*
| Strategy | Sites | Cost | C/N/S | Total Direct EIG | EIG/Unit | Species `>=0.05b` | Jaccard vs Opt |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
{_comp_table(co_cal)}

### `BLIND` Partition *(Random EIG SD={rand_blind['eig_sd']:.2f}, min={rand_blind['eig_min']:.2f}, max={rand_blind['eig_max']:.2f}, p95={rand_blind['eig_p95']:.2f})*
| Strategy | Sites | Cost | C/N/S | Total Direct EIG | EIG/Unit | Species `>=0.05b` | Jaccard vs Opt |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
{_comp_table(co_blind)}

## 4. Sensitivity Analysis (`10` Scenarios per Partition)

### `CAL`
| Scenario | Sites | Cost | C/N/S | Direct EIG | EIG/Unit | Jaccard vs Base |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
{_sens_table(se_cal)}

### `BLIND`
| Scenario | Sites | Cost | C/N/S | Direct EIG | EIG/Unit | Jaccard vs Base |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
{_sens_table(se_blind)}

### Robust Field-Investigation Candidates (`>= 75%` Selection Rate Across 10 Scenarios)
- **`CAL` (`{len(cal_rob)}` sites):** {", ".join(f"`{s}`" for s in cal_rob) if cal_rob else "None"}
- **`BLIND` (`{len(blind_rob)}` sites):** {", ".join(f"`{s}`" for s in blind_rob) if blind_rob else "None"}

## 5. Scientific Limitations & Unsupported Claims
- Field-team accuracy (`p_det`, `p_fp`, `n_visits`) is **assumed**, not measured empirically.
- Current-day field visits **cannot** directly prove historical occupancy (`W0–W2`) or **confirmed historical extinction**.
- Species detectability and site access costs may vary across seasons and weather beyond the static `audit_cost` supplied in `sites.csv`.
- `CAL` and `BLIND` plans are solved separately (`budget=30` each) to preserve strict partition isolation.
"""
    (ghost_out_dir / "ghost_expedition_report.md").write_text(md, encoding="utf-8")

    return {
        "cal_selected": m_cal["n_selected"],
        "cal_cost": m_cal["total_cost"],
        "cal_eig_bits": m_cal["total_eig_current_bits"],
        "cal_robust": m_cal["n_robust_candidates"],
        "blind_selected": m_blind["n_selected"],
        "blind_cost": m_blind["total_cost"],
        "blind_eig_bits": m_blind["total_eig_current_bits"],
        "blind_robust": m_blind["n_robust_candidates"],
    }
