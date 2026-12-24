# ARANYA — Mission 12 — Stage 7.1 Scientific & Optimisation Audit Report

**Audit target:** Uncommitted Stage 7 (`src/ghost/field_verification_model.py`, `src/ghost/ghost_expedition.py`, `scripts/run_ghost_stage7_expedition.py`, `tests/test_ghost_stage7_expedition.py`, and generated `outputs/ghost/ghost_expedition_*` files)  
**Branch:** `m12/ghost-intelligence` (`HEAD` = `401f5d1efe78b54ca6027eb7c548ae1573ceb23d`)  
**BLIND occupancy labels accessed:** **`False`** (`0` reads of BLIND rows from `reference_occupancy.csv`)  
**Code or previous-stage outputs modified:** **`False`** (strictly read-only audit)  
**Decision:** **`CONDITIONAL PASS`**

> **Summary:** Stage 7's exact binomial Bayesian EIG math, HiGHS MILP global optimality (`mip_gap = 0.0` + exact match against `2^14` exhaustive enumeration), baseline fairness (`500` feasible random trials, `0` violations, `0` beat MILP), partition isolation, traceability, and `98/98` regression tests **all pass**. The decision is **`CONDITIONAL PASS`** pending three concise documentation qualifications in `outputs/ghost/ghost_expedition_report.md` before final commit: (1) explicitly designate **`BLIND` (`30` units)** as the operational expedition candidate and **`CAL` (`30` units)** as a separate development/validation plan — **never** a combined `60`-unit expedition; (2) state explicitly that `audit_cost` (`1..5`) has no currency/person-day unit and no supplied species-specific verification costs (shared multi-species visit assumption); and (3) state explicitly that `robust_candidate` reflects cost-information efficiency under tested scenarios, **not** proof of highest ecological importance.

---

## 1. Official Budget Interpretation

- Official budget = **`30` resource units**.
- Stage 7 generates **two alternative, mutually exclusive `30`-unit plans** (`0` overlap in selected or available sites):
  - **Operational Expedition Candidate (`BLIND`):** **`20` unique sites**, cost **`30.0 / 30`**, remaining **`0.0`**, region counts **`CENTRAL: 5`, `NORTH: 8`, `SOUTH: 7`** (`>= 2` each), `0` duplicates, `100%` traceable `source_reference`. Subject to competition partition rules; zero `BLIND` occupancy labels accessed.
  - **Development & Validation Comparison (`CAL`):** **`18` unique sites**, cost **`30.0 / 30`**, remaining **`0.0`**, region counts **`CENTRAL: 4`, `NORTH: 10`, `SOUTH: 4`** (`>= 2` each), `0` duplicates, `100%` traceable `source_reference`.
- **Prohibition:** `CAL` and `BLIND` **must NEVER be combined** into a `60`-unit operational expedition.

---

## 2. Operational `BLIND` Plan Validation

| Check | Result |
| --- | --- |
| Total `audit_cost` `<= 30` | **PASS** (`30.0 / 30.0`, residual `0.0`) |
| `>= 2` selected sites per region | **PASS** (`CENTRAL=5`, `NORTH=8`, `SOUTH=7`) |
| No duplicate selected sites | **PASS** (`20` unique / `20` rows) |
| Traceable source evidence | **PASS** (`20/20` non-null `source_reference` linking Stage 5.2 ledger + Stage 6 SSI) |
| Zero `BLIND` occupancy label access | **PASS** (`occupied` absent; `0` reads from `reference_occupancy.csv`) |
| All field accuracy params flagged assumed | **PASS** (`20/20` `verification_params_are_assumed == True`) |
| Synthetic detector outputs tagged | **PASS** (`20/20` `is_synthetic == True`) |

---

## 3. Primary Objective vs Secondary Measures vs Conservation Preferences

Verified across all **`120`** site rows in `ghost_expedition_site_scores.csv`:
- **`conservation_mode`:** `neutral` (`120 / 120` rows).
- **`verification_scenario`:** `moderate` (`120 / 120` rows).
- **`max |objective_value - site_eig_current_bits|`:** **`0.00e+00`** — exact mathematical proof that the primary MILP **purely maximises direct current-presence (`W3`) Expected Information Gain (bits)** and does **not** blend or double-count secondary measures.

| Layer | Variables | Role in Primary MILP |
| --- | --- | --- |
| **A. Primary Objective** | `site_eig_current_bits` = $\sum_{s=1}^{10} \text{EIG}_{\text{curr}}(i, s)$ | **Optimised directly** (`w_s = 1`, neutral) |
| **B. Secondary Diagnostics** | `mean_param_uncertainty_w3`, `mean_model_sensitivity_w3`, `mean_ssi_w3`, `site_indirect_loss_ev_bits`, `mean_hist_entropy_w0_w2_bits` | **Reported separately**; only enter explicit sensitivity scenarios (`weights_multi_criteria_unc`, `weights_cons_plus_multi`) |
| **C. Conservation Preferences** | Neutral `w_s = 1` (primary) vs supplied `species.csv::conservation_weight` (`1..4`, mean `2.3`, normalised to `1.0`) | **Neutral in primary**; supplied weights evaluated separately (`cons_supplied_species_weight`) |

---

## 4. Field-Cost & Accuracy Assumptions Audit

- **`sites.csv` schema:** `['site_id', 'region', 'elevation_m', 'initial_canopy', 'initial_isolation', 'audit_cost']`.
  - `audit_cost` is integer **`[1, 2, 3, 4, 5]`** (abstract resource units; no currency or person-day unit defined in dataset).
  - **No species-specific verification costs are supplied.** Treating `audit_cost` once per site assumes a **shared multi-species survey** (e.g., concurrent acoustic, camera, and transect deployment covering all `10` species with zero marginal per-species cost). If specialist taxa require separate dedicated field teams, real-world per-site cost would exceed `audit_cost`.
- **`species.csv` schema:** `['species_id', 'guild', 'audio_suitability', 'camera_suitability', 'conservation_weight']`.
  - `conservation_weight` is integer **`[1, 2, 3, 4]`** (`mean = 2.3`).
- **Field-team accuracy (`p_det`, `p_fp`, `n_visits`):** **NOT supplied in the dataset** — every value (`conservative`, `moderate`, `high_confidence`, `species_difficulty_scaled`) is explicitly tagged **`is_assumption = True`** (never represented as measured ecological truth).

---

## 5. Independent Binomial Bayesian EIG Verification

Verified against a completely independent pure-Python `math.comb` / `math.log2` implementation across **10 synthetic test cases** and **all `1,200` production `(site, species)` pairs** (`120 × 10`, reconstructed directly from `ghost_ledger_{cal,blind}.csv` `W3`):

| Test Case (`pi, p_det, p_fp, V`) | Independent EIG | Impl EIG | `|err|` | `sum P(M)` |
| --- | ---: | ---: | ---: | ---: |
| `0.00, 0.850, 0.020, 3` | `0.000000` | `0.000000` | `0.00e+00` | `1.000000000000` |
| `1.00, 0.850, 0.020, 3` | `0.000000` | `0.000000` | `0.00e+00` | `1.000000000000` |
| `0.50, 0.850, 0.020, 0` | `0.000000` | `0.000000` | `0.00e+00` | `1.000000000000` |
| `0.50, 0.300, 0.300, 3` | `0.000000` | `0.000000` | `1.11e-16` | `1.000000000000` |
| `0.50, 0.100, 0.800, 3` *(inverted)* | `0.745356` | `0.745356` | `3.55e-07` | `1.000000000000` |
| `0.50, 0.700, 0.050, 2` *(`conservative`)* | `0.593340` | `0.593340` | `3.21e-07` | `1.000000000000` |
| `0.50, 0.850, 0.020, 3` *(`moderate`)* | `0.920664` | `0.920664` | `3.15e-07` | `1.000000000000` |
| `0.50, 0.950, 0.005, 3` *(`high_confidence`)* | `0.988655` | `0.988655` | `3.56e-07` | `1.000000000000` |
| `0.15, 0.850, 0.020, 3` | `0.561525` | `0.561525` | `4.36e-08` | `1.000000000000` |
| `0.73, 0.620, 0.040, 4` | `0.621659` | `0.621659` | `4.34e-07` | `1.000000000000` |

- **Max synthetic EIG error:** **`4.34e-07`** (6-decimal rounding).
- **All `1,200` production `(site, species)` pairs:** **`0` bound violations** (`0 <= EIG <= H_2(pi)`).
- **Max site-sum difference across all `120` sites:** **`2.53e-06`** (pure sum of 10× 6-decimal rounding).
- **Indirect local-loss bound:** **`0` sites** with `site_indirect_loss_ev_bits > site_eig_current_bits`; **`0` sites** with `site_eig_current_bits > site_prior_entropy_w3_bits`. Clearly labelled indirect evidence — never direct historical verification (`W0–W2`).

---

## 6. MILP Optimality & Exhaustive Enumeration Verification

Raw `scipy.optimize.milp` (HiGHS) diagnostics:

| Partition | `success` | `status` | HiGHS Message | Objective (bits) | Dual Bound | `mip_gap` | Cost Residual | Regional Surplus (`C/N/S` above `2`) | Matches CSV |
| :---: | :---: | :---: | --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`CAL`** | `True` | `0` | `HiGHS Status 7: Optimal` | `80.946927` | `80.946927` | **`0.0`** | `+0.0` (`30/30`) | `2 / 8 / 2` | **`True`** |
| **`BLIND`** | `True` | `0` | `HiGHS Status 7: Optimal` | `76.042065` | `76.042065` | **`0.0`** | `+0.0` (`30/30`) | `3 / 6 / 5` | **`True`** |

**Exhaustive `2^14 = 16,384` brute-force validation** (`CAL` 14-site slice: `5C / 5N / 4S`, `budget = 18`, `>= 2` per region):
- Feasible subsets: **`265`**.
- Brute-force global optimum: **`27.989047` bits**.
- `solve_expedition_milp` optimum: **`27.989047` bits** (**exact match**).

---

## 7. Baseline Fairness Audit (`budget <= 30`, `>= 2/region`, `0` duplicates)

- **Random sampling procedure (`A`):** `500` deterministic trials (`seed = 42`), each generating a uniform random permutation of all `60` sites and applying `_select_greedy_ordered` (Phase 1 reserves minimum cost for unfulfilled regions to guarantee feasibility `>= 2` per region; Phase 2 fills remaining budget greedily in permutation order). Note: because Phase 2 fills greedily along random permutations, this represents a **feasible random-priority baseline**, not a uniform distribution over the combinatorial polytope — worth noting explicitly as a sampling caveat.
- **Verified across all `500` trials per partition:** **`0` constraint violations**, **`0` trials beat MILP**!

| Partition | Random Mean (SD) | Min | `p5 / p25 / p50 / p75 / p95` | Max | Cheapest-First | Unc-First | **MILP Opt** |
| :---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `CAL` | `37.62` (`6.56`) | `22.12` | `[27.28, 33.15, 37.03, 41.89, 49.03]` | `60.64` | `71.40` *(ok)* | `57.57` *(ok)* | **`80.95`** |
| `BLIND` | `35.01` (`5.86`) | `19.62` | `[25.70, 31.08, 34.62, 38.90, 44.58]` | `56.78` | `70.89` *(ok)* | `46.06` *(ok)* | **`76.04`** |

All four strategies report the exact same `site_eig_current_bits` metric under identical constraints.

---

## 8. Sensitivity Analysis Breakdown (`10` Scenarios per Partition)

| Partition | Robust (`>=75%`) | Accuracy-Sensitive | Conservation-Weight-Sensitive | Cost-Sensitive (`3` cost scenarios) | `cost_uniform_2` Symmetric Diff |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `CAL` | **`17`** | **`0`** (`[]`) | `4` (`SITE-023, 033` dropped; `SITE-066, 068` added) | **`23`** sites | `19` site swaps (`Jaccard = 0.27`) |
| `BLIND` | **`18`** | `3` (`SITE-009, 031, 038`) | `3` (`SITE-009, 031` dropped; `SITE-043` added) | **`24`** sites | `21` site swaps (`Jaccard = 0.25`) |

- **Critical interpretation safeguard:** Selection stability (`robust_candidate`) reflects **favourable cost-to-information ratio under tested model perturbations** — it is **NOT** proof that a site holds the highest intrinsic ecological or conservation importance (an expensive high-importance site may remain unselected solely due to budget efficiency).

---

## 9. Regression, Isolation & Integrity

- **Full test suite (`.\.venv\Scripts\python.exe -m pytest -q`):** **`98 passed in 21.08s`** (`82` Mission 02 + `16` Mission 12).
- **Mission 02 & Stages 1–6 untouched:** `git diff --stat` is empty (`0` modified tracked files).
- **Zero `BLIND` occupancy label access:** `occupied` absent from all `4` Stage 7 CSVs; `CAL` and `BLIND` remain completely disjoint (`0` overlap).
- **Synthetic tagging & traceability:** `100%` `is_synthetic == True`, `100%` `verification_params_are_assumed == True`, `100%` non-null `source_reference`.

---

## 10. Minor Documentation Qualifications Before Commit & Final Decision

Before committing Stage 7 locally, add three brief clarifications to `outputs/ghost/ghost_expedition_report.md` (no code changes to optimiser/EIG math needed):
1. Explicitly designate **`BLIND` (`30` units, `20` sites)** as the operational expedition candidate and **`CAL` (`30` units, `18` sites)** as the development/validation comparison (never combined into `60` units).
2. State explicitly that `audit_cost` (`1..5`) has no currency/person-day unit and no species-specific verification costs (shared multi-species visit assumption), and note the random-permutation greedy sampling procedure for Baseline A.
3. State explicitly that `robust_candidate` (`>= 75%`) reflects cost-information efficiency under tested scenarios, **not** proof of highest ecological importance.

**Decision: `CONDITIONAL PASS`** — mathematically optimal, fair, traceable, and leak-free; ready for local commit once those three brief report clarifications are applied.
