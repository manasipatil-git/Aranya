# ARANYA Mission 12 — Stage 7 Ghost Expedition Planner Report

- **Optimiser:** Exact binary integer linear programming (`scipy.optimize.milp`, HiGHS).
- **Upstream inputs:** Frozen Stage 4/5.2 Ghost Ledger (`B=200`, `seed=42`) + frozen Stage 6 Sensor Shadow Index (`4,800/4,800` exact) + supplied `sites.csv::audit_cost` and `species.csv::conservation_weight`.
- **Official constraints (enforced identically within each partition):**
  - Total budget **`<= 30` resource units** (`sites.csv::audit_cost` = abstract integer units `1..5`, NOT currency, person-days, or measured field costs; assumes a single concurrent visit covers all 10 species — no species-specific verification costs are supplied).
  - Minimum **`2` selected sites per region** (`CENTRAL`, `NORTH`, `SOUTH`).
  - Each site selected at most once (`x_i in {0, 1}`).
- **Operational vs validation designation (alternative plans — NEVER combined into 60 units):**
  - **OPERATIONAL EXPEDITION CANDIDATE — `BLIND` partition:** **`20` sites**, **`30` resource units**, **`CENTRAL: 5`, `NORTH: 8`, `SOUTH: 7`** (subject to competition partition rules; zero `BLIND` occupancy labels accessed).
  - **Development & validation comparison — `CAL` partition:** **`18` sites**, **`30` resource units**, **`CENTRAL: 4`, `NORTH: 10`, `SOUTH: 4`**.
  - These two `30`-unit plans are **mutually exclusive alternatives** and must **never** be presented as a combined `60`-unit expedition.
- **BLIND occupancy labels accessed?** **`False`** (`0` tuning or evaluation against BLIND ground truth).
- **Synthetic detector outputs tagged?** **`True`** (`is_synthetic = True`).

## 1. Objective Function & Field-Verification Assumptions

### Primary Production Objective (Neutral Scientific Information)
$$\max_{x \in \{0,1\}^N} \sum_{i=1}^{N} x_i \sum_{s=1}^{10} \text{EIG}_{\text{curr}}(i, s) \qquad \text{s.t.} \quad \sum_i \text{audit\_cost}_i x_i \le 30,\; \sum_{i \in r} x_i \ge 2 \;\forall r$$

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

## 2. Selected Expedition Plans (`budget <= 30`, `>= 2` Sites per Region — Two Alternative Plans, Never Combined)

> **Official budget note:** `CAL` (`30` units) and `BLIND` (`30` units) are **alternative, independent plans**, **NOT** a single `60`-unit expedition. The **`BLIND` plan (`20` sites, `30` units, `CENTRAL: 5, NORTH: 8, SOUTH: 7`)** is designated the **operational expedition candidate**; `CAL` (`18` sites, `30` units) is retained for development and validation comparison.

### `CAL` Partition — Development & Validation Comparison · `18` Sites · Cost `30/30` (Remaining: `0`) · `C/N/S = 4/10/4` · Total Direct `W3` EIG: **`80.95` bits**
| Site | Region | Cost | Direct EIG (bits) | EIG/Unit | Indirect Loss (bits) | Mean `W3` SSI | Robustness (10 Scen.) | Top 3 Species of Interest |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `SITE-105` | `CENTRAL` | 1 | **5.29** | 5.29 | 0.61 | 0.60 | `robust_candidate` (100%) | SP03(0.92b);SP05(0.90b);SP06(0.88b) |
| `SITE-084` | `CENTRAL` | 1 | **4.73** | 4.73 | 1.74 | 0.62 | `robust_candidate` (100%) | SP02(0.84b);SP04(0.74b);SP06(0.73b) |
| `SITE-080` | `CENTRAL` | 1 | **4.07** | 4.07 | 1.15 | 0.54 | `robust_candidate` (90%) | SP03(0.82b);SP10(0.77b);SP07(0.76b) |
| `SITE-018` | `CENTRAL` | 1 | **2.77** | 2.77 | 0.18 | 0.67 | `robust_candidate` (80%) | SP10(0.80b);SP04(0.70b);SP08(0.49b) |
| `SITE-002` | `NORTH` | 1 | **4.36** | 4.36 | 0.92 | 0.77 | `robust_candidate` (90%) | SP08(0.92b);SP07(0.86b);SP04(0.64b) |
| `SITE-115` | `NORTH` | 1 | **4.11** | 4.11 | 0.35 | 0.75 | `robust_candidate` (90%) | SP06(0.79b);SP02(0.64b);SP04(0.64b) |
| `SITE-064` | `NORTH` | 1 | **3.45** | 3.45 | 0.42 | 0.67 | `robust_candidate` (90%) | SP07(0.87b);SP08(0.86b);SP03(0.51b) |
| `SITE-119` | `NORTH` | 2 | **5.21** | 2.60 | 0.52 | 0.59 | `robust_candidate` (100%) | SP01(0.89b);SP06(0.89b);SP04(0.79b) |
| `SITE-106` | `NORTH` | 3 | **7.40** | 2.47 | 1.41 | 0.85 | `robust_candidate` (100%) | SP01(0.92b);SP07(0.91b);SP06(0.91b) |
| `SITE-042` | `NORTH` | 2 | **4.58** | 2.29 | 0.56 | 0.62 | `robust_candidate` (90%) | SP07(0.88b);SP02(0.79b);SP10(0.70b) |
| `SITE-006` | `NORTH` | 3 | **6.69** | 2.23 | 1.74 | 0.74 | `robust_candidate` (100%) | SP02(0.92b);SP04(0.91b);SP10(0.88b) |
| `SITE-055` | `NORTH` | 2 | **4.43** | 2.21 | 1.22 | 0.67 | `robust_candidate` (90%) | SP01(0.66b);SP09(0.64b);SP10(0.63b) |
| `SITE-107` | `NORTH` | 2 | **3.99** | 2.00 | 1.07 | 0.63 | `robust_candidate` (80%) | SP09(0.92b);SP03(0.82b);SP02(0.76b) |
| `SITE-033` | `NORTH` | 3 | **5.98** | 1.99 | 2.34 | 0.72 | `robust_candidate` (80%) | SP08(0.91b);SP10(0.91b);SP06(0.91b) |
| `SITE-081` | `SOUTH` | 1 | **3.31** | 3.31 | 0.39 | 0.42 | `robust_candidate` (90%) | SP03(0.89b);SP06(0.88b);SP10(0.66b) |
| `SITE-053` | `SOUTH` | 2 | **5.07** | 2.54 | 0.75 | 0.52 | `robust_candidate` (90%) | SP07(0.88b);SP10(0.86b);SP04(0.84b) |
| `SITE-036` | `SOUTH` | 2 | **4.06** | 2.03 | 0.57 | 0.62 | `robust_candidate` (80%) | SP01(0.90b);SP02(0.77b);SP05(0.65b) |
| `SITE-023` | `SOUTH` | 1 | **1.45** | 1.45 | 0.08 | 0.38 | `moderate_robustness` (50%) | SP04(0.54b);SP06(0.38b);SP09(0.32b) |

### `BLIND` Partition — OPERATIONAL EXPEDITION CANDIDATE (Frozen Optimiser, Zero Labels Touched) · `20` Sites · Cost `30/30` (Remaining: `0`) · `C/N/S = 5/8/7` · Total Direct `W3` EIG: **`76.04` bits**
| Site | Region | Cost | Direct EIG (bits) | EIG/Unit | Indirect Loss (bits) | Mean `W3` SSI | Robustness (10 Scen.) | Top 3 Species of Interest |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `SITE-041` | `CENTRAL` | 1 | **4.54** | 4.54 | 1.47 | 0.56 | `robust_candidate` (100%) | SP07(0.90b);SP03(0.84b);SP01(0.77b) |
| `SITE-040` | `CENTRAL` | 1 | **3.42** | 3.42 | 1.14 | 0.43 | `robust_candidate` (90%) | SP08(0.92b);SP09(0.46b);SP02(0.45b) |
| `SITE-113` | `CENTRAL` | 3 | **5.39** | 1.80 | 2.52 | 0.72 | `robust_candidate` (100%) | SP10(0.92b);SP03(0.89b);SP07(0.86b) |
| `SITE-063` | `CENTRAL` | 3 | **4.87** | 1.62 | 1.43 | 0.74 | `robust_candidate` (100%) | SP07(0.92b);SP04(0.91b);SP05(0.80b) |
| `SITE-001` | `CENTRAL` | 2 | **3.19** | 1.60 | 1.32 | 0.52 | `robust_candidate` (80%) | SP07(0.92b);SP03(0.88b);SP01(0.72b) |
| `SITE-114` | `NORTH` | 1 | **5.53** | 5.53 | 1.56 | 0.74 | `robust_candidate` (100%) | SP03(0.90b);SP01(0.88b);SP07(0.78b) |
| `SITE-004` | `NORTH` | 1 | **4.74** | 4.74 | 0.47 | 0.73 | `robust_candidate` (100%) | SP04(0.91b);SP01(0.91b);SP02(0.83b) |
| `SITE-062` | `NORTH` | 1 | **4.11** | 4.11 | 1.14 | 0.70 | `robust_candidate` (90%) | SP04(0.90b);SP03(0.88b);SP06(0.78b) |
| `SITE-026` | `NORTH` | 1 | **4.11** | 4.11 | 0.67 | 0.75 | `robust_candidate` (90%) | SP09(0.88b);SP08(0.84b);SP07(0.54b) |
| `SITE-077` | `NORTH` | 1 | **3.61** | 3.61 | 0.71 | 0.70 | `robust_candidate` (90%) | SP10(0.83b);SP02(0.68b);SP04(0.54b) |
| `SITE-047` | `NORTH` | 2 | **5.70** | 2.85 | 1.83 | 0.85 | `robust_candidate` (100%) | SP06(0.86b);SP10(0.83b);SP04(0.80b) |
| `SITE-039` | `NORTH` | 2 | **3.83** | 1.91 | 0.52 | 0.86 | `robust_candidate` (90%) | SP04(0.86b);SP03(0.66b);SP01(0.55b) |
| `SITE-015` | `NORTH` | 2 | **3.66** | 1.83 | 1.17 | 0.68 | `robust_candidate` (80%) | SP04(0.92b);SP02(0.64b);SP09(0.43b) |
| `SITE-099` | `SOUTH` | 1 | **4.06** | 4.06 | 0.43 | 0.53 | `robust_candidate` (100%) | SP04(0.92b);SP05(0.89b);SP01(0.66b) |
| `SITE-088` | `SOUTH` | 1 | **2.81** | 2.81 | 0.74 | 0.34 | `robust_candidate` (90%) | SP08(0.89b);SP09(0.83b);SP04(0.57b) |
| `SITE-083` | `SOUTH` | 1 | **2.30** | 2.30 | 0.00 | 0.45 | `robust_candidate` (80%) | SP04(0.76b);SP07(0.56b);SP10(0.34b) |
| `SITE-096` | `SOUTH` | 1 | **1.92** | 1.92 | 0.30 | 0.37 | `robust_candidate` (80%) | SP04(0.92b);SP09(0.59b);SP01(0.13b) |
| `SITE-028` | `SOUTH` | 2 | **3.70** | 1.85 | 0.54 | 0.39 | `robust_candidate` (90%) | SP02(0.92b);SP09(0.91b);SP04(0.72b) |
| `SITE-031` | `SOUTH` | 2 | **3.07** | 1.53 | 1.45 | 0.40 | `moderate_robustness` (50%) | SP03(0.81b);SP01(0.52b);SP05(0.46b) |
| `SITE-009` | `SOUTH` | 1 | **1.50** | 1.50 | 0.66 | 0.48 | `moderate_robustness` (60%) | SP03(0.81b);SP04(0.17b);SP07(0.15b) |

## 3. Baseline Comparison (Identical Constraints, `500` Random Trials, `seed=42`)

### `CAL` Partition *(Random EIG SD=6.56, min=22.12, max=60.64, p95=49.03)*
| Strategy | Sites | Cost | C/N/S | Total Direct EIG | EIG/Unit | Species `>=0.05b` | Jaccard vs Opt |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `A_random_feasible_mean_500_trials_seed42` | 10.02 | 30.0 | 3.38/3.39/3.25 | **37.62** | 1.254 | 10.0 | 0.15 |
| `B_cheapest_first` | 19.0 | 29.0 | 4.0/7.0/8.0 | **71.40** | 2.462 | 10.0 | 0.61 |
| `C_highest_uncertainty_first` | 10.0 | 30.0 | 4.0/4.0/2.0 | **57.57** | 1.919 | 10.0 | 0.27 |
| `D_ghost_expedition_milp_optimised` | 18.0 | 30.0 | 4.0/10.0/4.0 | **80.95** | 2.698 | 10.0 | 1.00 |

### `BLIND` Partition *(Random EIG SD=5.86, min=19.62, max=56.78, p95=44.58)*
| Strategy | Sites | Cost | C/N/S | Total Direct EIG | EIG/Unit | Species `>=0.05b` | Jaccard vs Opt |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `A_random_feasible_mean_500_trials_seed42` | 10.63 | 30.0 | 3.44/3.55/3.64 | **35.01** | 1.167 | 10.0 | 0.16 |
| `B_cheapest_first` | 21.0 | 29.0 | 4.0/9.0/8.0 | **70.89** | 2.444 | 10.0 | 0.78 |
| `C_highest_uncertainty_first` | 9.0 | 30.0 | 3.0/4.0/2.0 | **46.06** | 1.535 | 10.0 | 0.16 |
| `D_ghost_expedition_milp_optimised` | 20.0 | 30.0 | 5.0/8.0/7.0 | **76.04** | 2.535 | 10.0 | 1.00 |

## 4. Sensitivity Analysis (`10` Scenarios per Partition)

### `CAL`
| Scenario | Sites | Cost | C/N/S | Direct EIG | EIG/Unit | Jaccard vs Base |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| `acc_conservative` | 18 | 30 | 4/10/4 | 49.77 | 1.659 | 1.00 |
| `acc_moderate_baseline` | 18 | 30 | 4/10/4 | 80.95 | 2.698 | 1.00 |
| `acc_high_confidence` | 18 | 30 | 4/10/4 | 87.56 | 2.918 | 1.00 |
| `acc_species_difficulty_scaled` | 18 | 30 | 4/10/4 | 78.77 | 2.626 | 1.00 |
| `cons_supplied_species_weight` | 18 | 30 | 4/9/5 | 80.62 | 2.687 | 0.80 |
| `cost_uniform_2` | 15 | 30 | 5/8/2 | 83.01 | 2.767 | 0.27 |
| `cost_isolation_surcharge` | 15 | 30 | 3/10/2 | 71.27 | 2.376 | 0.74 |
| `cost_minus_20pct_floor1` | 19 | 30 | 6/10/3 | 89.78 | 2.993 | 0.76 |
| `weights_multi_criteria_unc` | 18 | 30 | 4/10/4 | 80.95 | 2.698 | 1.00 |
| `weights_cons_plus_multi` | 18 | 30 | 4/9/5 | 80.62 | 2.687 | 0.80 |

### `BLIND`
| Scenario | Sites | Cost | C/N/S | Direct EIG | EIG/Unit | Jaccard vs Base |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| `acc_conservative` | 19 | 30 | 6/8/5 | 46.85 | 1.562 | 0.86 |
| `acc_moderate_baseline` | 20 | 30 | 5/8/7 | 76.04 | 2.535 | 1.00 |
| `acc_high_confidence` | 20 | 30 | 5/8/7 | 82.32 | 2.744 | 1.00 |
| `acc_species_difficulty_scaled` | 20 | 30 | 5/8/7 | 73.26 | 2.442 | 1.00 |
| `cons_supplied_species_weight` | 19 | 30 | 5/9/5 | 75.96 | 2.532 | 0.86 |
| `cost_uniform_2` | 15 | 30 | 6/7/2 | 73.56 | 2.452 | 0.25 |
| `cost_isolation_surcharge` | 18 | 30 | 5/8/5 | 70.68 | 2.356 | 0.90 |
| `cost_minus_20pct_floor1` | 20 | 30 | 5/10/5 | 83.46 | 2.782 | 0.60 |
| `weights_multi_criteria_unc` | 20 | 30 | 5/8/7 | 76.04 | 2.535 | 1.00 |
| `weights_cons_plus_multi` | 20 | 30 | 5/8/7 | 76.04 | 2.535 | 1.00 |

### Robust Field-Investigation Candidates (`>= 75%` Selection Rate Across 10 Scenarios)
> **Interpretation safeguard:** `robust_candidate` indicates **selection stability and favourable cost-to-information efficiency across the tested scenarios**. It does **not** establish intrinsic ecological importance, conservation priority, or biological rarity.

- **`CAL` (`17` sites):** `SITE-006`, `SITE-106`, `SITE-119`, `SITE-084`, `SITE-105`, `SITE-002`, `SITE-055`, `SITE-053`, `SITE-042`, `SITE-080`, `SITE-081`, `SITE-115`, `SITE-064`, `SITE-033`, `SITE-018`, `SITE-036`, `SITE-107`
- **`BLIND` (`18` sites):** `SITE-004`, `SITE-047`, `SITE-099`, `SITE-041`, `SITE-114`, `SITE-063`, `SITE-113`, `SITE-077`, `SITE-026`, `SITE-028`, `SITE-088`, `SITE-062`, `SITE-039`, `SITE-040`, `SITE-001`, `SITE-015`, `SITE-083`, `SITE-096`

## 5. Scientific Limitations & Unsupported Claims
- **Resource cost units & shared-visit assumption:** `sites.csv::audit_cost` represents **abstract integer resource units (`1..5`)**, **NOT** currency, person-days, or measured field costs. One site-level visit currently assumes concurrent verification of all ten species; **no species-specific verification costs are supplied**. This is a modelling assumption requiring field-team validation before real-world deployment.
- **Field-team accuracy assumptions:** `p_det`, `p_fp`, and `n_visits` are **assumed**, not measured empirically.
- **Robustness interpretation:** `robust_candidate` indicates selection stability and cost-to-information efficiency across tested scenarios — **not** ecological importance, conservation priority, or biological rarity.
- **Historical limits:** Current-day field visits **cannot** directly prove historical occupancy (`W0–W2`) or **confirmed historical extinction**.
- **Alternative plans (never combined):** `BLIND` (`20` sites, `30` units, operational candidate) and `CAL` (`18` sites, `30` units, development/validation comparison) are separate `30`-unit plans and must **never** be presented as a combined `60`-unit expedition.
- **Random baseline sampling note:** Baseline A applies greedy regional-minimum feasibility completion along `500` uniform random site permutations (`seed=42`).
