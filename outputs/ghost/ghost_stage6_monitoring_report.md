# ARANYA Mission 12 — Stage 6 Monitoring-Condition Sensitivity Analysis & Sensor Shadow Index Report

*(Updated per Stage 6.2 scientific corrections; Stage 6.1 audit report preserved unchanged at `outputs/ghost/ghost_stage6_1_validation_report.md`.)*

- **Analysis type:** **`monitoring_condition_sensitivity_frozen_occupancy`** (NOT counterfactual ecological posterior recomputation).
- **Model basis:** Frozen CAL-trained Stage 3 observation models (`Model A`: $p_{11}$, `Model B`: $p_{10}$, fitted on all `n = 25,653` valid CAL observations; in-sample for CAL diagnostics, out-of-sample for BLIND) + frozen Stage 4 occupancy posteriors (`ghost_dynamic_hmm_fp_v1.0`, `B=200`, `seed=42`).
- **Ecological posteriors recomputed per scenario?** **`False`** — see Section 2 for the mathematical proof.
- **BLIND labels accessed?** **`False`** (`0` tuning or evaluation on BLIND).
- **Synthetic detector outputs tagged?** **`True`** (`is_synthetic = True`).
- **Non-causal disclaimer:** All four scenarios are **model-based monitoring-condition sensitivity diagnostics**, **NOT causal estimates**. Firmware (`F1`/`F2`), wave, region, and time of day remain observationally confounded.

## 1. Mathematical Definitions

- **Sensor Shadow Index (SSI):** Under a neutral `50:50` prior ($H_0 = 1$ bit), exact expected posterior binary entropy over all $2^K$ valid observation vectors ($K \le 12$):
  $$\text{SSI} = \sum_{y \in \{0,1\}^K} P(y) \, H_2\!\big(P(z=1 \mid y)\big) \in [0, 1]$$
  - `SSI = 0`: perfectly informative monitoring · `SSI = 1`: completely uninformative (`K = 0` or $p_{11} = p_{10}$).
  - **Monitoring Information Gain:** `MIG = 1 - SSI` (bits).
  - **Production method:** `4,800 / 4,800` cells use `exact_enumeration` (`K in [5, 12]`, `0` Monte Carlo fallback used in production). The unused MC fallback uses unbiased prior-weighted stratified sampling (`n1 = mc_samples // 2`, `n0 = mc_samples - n1`, weighted by `prior_p` and `1 - prior_p`).
- **Distinct observation risks:** `miss_risk` = $\prod_j (1-p_{11,j})$ · `false_report_risk` = $1 - \prod_j (1-p_{10,j})$ (conditional independence assumed given $(z, x)$).

## 2. Why Ecological Posteriors Are Held Frozen (No Counterfactual Posterior Fabrication)

Stage 6 computes **model-implied detection rates** holding Stage 4's ecological occupancy posteriors (`frozen_stage4_occ_mean`) fixed:
$$\text{model\_implied\_det\_rate}^{(s)} = \hat{p}_{\text{present}}^{\text{Stage 4 frozen}} \cdot \hat{p}_{11}^{(s)} + \left(1 - \hat{p}_{\text{present}}^{\text{Stage 4 frozen}}\right) \cdot \hat{p}_{10}^{(s)}$$

Genuine scenario-specific posterior recomputation is **not fabricated** for two mathematical reasons:
1. **Mismatched-likelihood fallacy on observed data:** Conditioning observed outcomes $y^{(D)}$ (e.g., `SOUTH W2–W3` generated under `F2`, `p10 ≈ 0.108`) on counterfactual `F1` likelihoods (`p10 ≈ 0.021`) inside the HMM treats `F2` false positives as genuine `F1` detections and *wrongly inflates* occupancy.
2. **Forward-simulation prior tautology:** Forward-simulating synthetic outcomes $y^{(s)} \sim P(y \mid z \sim P_{\text{Stage 4}}, x^{(s)})$ and re-inferring $P(z \mid y^{(s)}, x^{(s)})$ under that same assumed prior recovers the prior's own mean when averaged over simulated draws ($\mathbb{E}_{z, y^{(s)}}[P(z \mid y^{(s)}, x^{(s)})] = P_{\text{Stage 4}}(z)$). That does **not** reproduce site-specific posteriors conditioned on actual observations $y^{(D)}$ — individual simulated draws only fluctuate around the assumed prior with variance governed by $x^{(s)}$.

## 3. Monitoring-Condition Sensitivity Comparison (`W3 − W0`, Percentage Points)

**Quantity distinctions:**
- **Observed Raw (`y`):** Unchanged observed detector-report rate (`observed_raw_report_rate`, identical across scenarios).
- **Frozen Stage 4 Occ:** Unchanged Stage 4 HMM posterior occupancy mean (`frozen_stage4_occ_mean`, NOT recomputed per scenario).
- **Model-Implied D / A / B / C:** Frozen Stage 4 occupancy propagated through frozen Stage 3 `Model A`/`B` under each scenario's monitoring covariates (`model_implied_det_rate`).
- **Scenario A (`W0` Std):** **Joint 5-covariate shift** (`firmware`, `noise_index_clean`, `obstruction_index_clean`, `rain_index_clean`, `effort_ratio` replaced by `CAL W0` mode/median within each of the 18 `(region, modality, time_of_day)` strata). `D − A` does **not** isolate firmware alone.
- **Scenario B (`F1` Std):** Sets `firmware = 'F1'` on valid visits only. Unsupported cells lacking contemporaneous `F1` overlap are excluded as **`N/A (extrapolated)`**.
- **Scenario C (Valid-Visit Effort):** Sets `effort_ratio = 0.6875` (`CAL` median valid effort ratio) on **already-valid visits only**. It does **NOT** restore missing or zero-effort surveys (e.g., `NORTH W2–W3` missingness) and is **NOT** complete effort equalisation.

### `CAL` Validation
| Region | Observed Raw (`y`) | Frozen Stage 4 Occ | Model-Implied D | Scen A (`W0` Std) | Scen B (`F1` Std) | Scen C (Valid-Visit Effort) | Joint Shift (`D − A`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CENTRAL` | -5.0 pp | -11.1 pp | -4.0 pp | -2.8 pp | -6.1 pp | -2.6 pp | **-1.2 pp** |
| `NORTH` | -6.3 pp | -4.5 pp | -6.2 pp | -1.4 pp | -8.0 pp | -1.7 pp | **-4.8 pp** |
| `SOUTH` | +2.1 pp | -0.6 pp | +3.0 pp | -0.2 pp | N/A (extrapolated) | +4.0 pp | **+3.2 pp** |

### `BLIND` Inference (Zero Labels Touched)
| Region | Observed Raw (`y`) | Frozen Stage 4 Occ | Model-Implied D | Scen A (`W0` Std) | Scen B (`F1` Std) | Scen C (Valid-Visit Effort) | Joint Shift (`D − A`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CENTRAL` | -6.3 pp | -13.3 pp | -4.7 pp | -2.9 pp | -6.6 pp | -3.4 pp | **-1.8 pp** |
| `NORTH` | -7.9 pp | -7.6 pp | -6.3 pp | -1.9 pp | -8.1 pp | -1.9 pp | **-4.3 pp** |
| `SOUTH` | +2.7 pp | -3.3 pp | +2.7 pp | -0.6 pp | N/A (extrapolated) | +3.7 pp | **+3.3 pp** |

### Excluded Extrapolated Cells (Preserved in `monitoring_replay_*.csv`, Excluded from Validated Comparisons)
| Partition | Scenario | Region | Wave | Support Flag | Status in Summary |
| --- | :---: | :---: | :---: | --- | --- |
| `CAL` | `B` | `SOUTH` | `W2` | `extrapolated_no_f1_overlap_in_wave` | Excluded from validated comparisons |
| `CAL` | `B` | `SOUTH` | `W3` | `extrapolated_no_f1_overlap_in_wave` | Excluded from validated comparisons |
| `BLIND` | `B` | `SOUTH` | `W2` | `extrapolated_no_f1_overlap_in_wave` | Excluded from validated comparisons |
| `BLIND` | `B` | `SOUTH` | `W3` | `extrapolated_no_f1_overlap_in_wave` | Excluded from validated comparisons |

## 4. Regional Sensor Shadow Index Summary (`CAL` & `BLIND`, Exact Enumeration)

| Partition | Region | `W0` SSI | `W1` SSI | `W2` SSI | `W3` SSI | Mean Miss Risk | Mean FP Risk |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CAL` | `CENTRAL` | 0.324 | 0.397 | 0.434 | 0.554 | 0.061 | 0.399 |
| `CAL` | `NORTH` | 0.325 | 0.398 | 0.656 | 0.712 | 0.109 | 0.374 |
| `CAL` | `SOUTH` | 0.339 | 0.473 | 0.395 | 0.488 | 0.037 | 0.503 |
| `BLIND` | `CENTRAL` | 0.323 | 0.440 | 0.449 | 0.548 | 0.063 | 0.409 |
| `BLIND` | `NORTH` | 0.350 | 0.398 | 0.667 | 0.711 | 0.114 | 0.376 |
| `BLIND` | `SOUTH` | 0.315 | 0.418 | 0.375 | 0.442 | 0.031 | 0.483 |

## 5. Top 5 Hardest-to-Observe Species (Highest Mean `SSI`, `CAL`)

| Species | Mean `SSI` | Mean Miss Risk | Mean False-Rep Risk |
| --- | ---: | ---: | ---: |
| `SP04` | **0.648** | 0.128 | 0.466 |
| `SP01` | **0.567** | 0.086 | 0.477 |
| `SP03` | **0.530** | 0.091 | 0.397 |
| `SP09` | **0.501** | 0.095 | 0.335 |
| `SP07` | **0.488** | 0.057 | 0.486 |

## 6. Known Limitations & Unsupported Conclusions

- **Frozen occupancy (no posterior replay):** Scenarios `A`–`D` evaluate model-implied detection-rate sensitivity with Stage 4 `p_present` held constant.
- **Non-causal & confounded:** `F2`, wave, region, and time of day are observationally confounded (`F2` is `night`-only in `CENTRAL`/`NORTH` and `100%` of `SOUTH W2–W3`).
- **Scenario C scope:** Adjusts continuous `effort_ratio` on already-valid visits only; does **not** restore missing/zero-effort surveys.
- **Excluded extrapolations:** `SOUTH W2–W3` Scenario `B` cells remain flagged `extrapolated_no_f1_overlap_in_wave` in CSV outputs and are replaced with `N/A (extrapolated)` in validated regional trend comparisons.
- **In-sample CAL observation model:** Stage 3 `Model A`/`B` in this sensitivity analysis are fitted on full `CAL` (in-sample for `CAL`, out-of-sample for `BLIND`).
- **Conditional independence:** SSI exact enumeration assumes repeated visits within a wave are conditionally independent given $(z, x)$.
- **No universal novelty claimed:** Integrates established entropy-based design diagnostics and model-based standardisation into ARANYA's reproducible monitoring audit framework.
