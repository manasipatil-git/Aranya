# ARANYA Mission 12 — Stage 4 Dynamic Occupancy & Ghost Intelligence Report

- **Model version:** `ghost_dynamic_hmm_fp_v1.0` (4-wave log-space forward–backward HMM with false-positive-aware observation likelihood)
- **Winning ecological spec (nested 5-fold CAL OOF):** **`species_region_habitat`** (both Stage 3 observation models AND state transition models re-fit inside every training fold — zero leakage!)
- **Sites represented:** **`120`** (`60` `CAL` OOF = `2,400` rows; `60` `BLIND` inference only = `2,400` rows)
- **BLIND labels accessed / accuracy computed?** **`False`**
- **Synthetic detector outputs tagged?** **`True`** (`is_synthetic = True`)
- **Stage 1, 1.1, 2, 3 outputs modified?** **`False`**

## 1. Nested 5-Fold CAL Validation vs Stage 2 Baselines

| Method | Brier Score (95% Site CI) | Log Loss | ROC-AUC | Precision | Recall | FPR | ECE | Calib Bias | W3–W0 Trend MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dynamic FP-HMM (`species_region_habitat`)** | **`0.0640`** (`[0.0564, 0.0727]`) | **`0.2091`** | **`0.9729`** | **`0.923`** | **`0.899`** | **`0.074`** | **`0.0099`** | **`-0.0099`** | **`0.0521`** |
| `baseline_a_any_report` | 0.2546 (`[0.2375, 0.2725]`) | — | — | 0.680 | 0.920 | 0.428 | 0.2546 | +0.1754 | 0.1433 |
| `baseline_b_repeated_k2` | 0.1821 (`[0.1646, 0.2029]`) | — | — | 0.873 | 0.742 | 0.107 | 0.1821 | -0.0746 | 0.1433 |
| `baseline_b_repeated_k3` | 0.2504 (`[0.2263, 0.2746]`) | — | — | 0.953 | 0.522 | 0.026 | 0.2504 | -0.2246 | 0.1367 |
| `baseline_b_repeated_k4` | 0.3421 (`[0.3141, 0.3708]`) | — | — | 0.992 | 0.314 | 0.002 | 0.3421 | -0.3396 | 0.1267 |
| `baseline_c_simple_occupancy_no_fp` | 0.2487 (`[0.2312, 0.2669]`) | — | — | 0.680 | 0.920 | 0.428 | 0.2355 | +0.1948 | 0.1359 |

## 2. Did the `SOUTH` Phantom Surge Resolve? (`CAL` OOF Validation)

| Wave | True `CAL` Occ | **Dynamic FP-HMM** (95% CI) | `any_report` | `simple_occ_no_fp` | `repeated_k2` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `W0` | **0.540** | **`0.533`** (`[0.475, 0.596]`) | 0.660 | 0.676 | 0.475 |
| `W1` | **0.555** | **`0.540`** (`[0.482, 0.596]`) | 0.730 | 0.748 | 0.425 |
| `W2` | **0.525** | **`0.541`** (`[0.495, 0.586]`) | 0.835 | 0.846 | 0.600 |
| `W3` | **0.525** | **`0.527`** (`[0.478, 0.577]`) | 0.810 | 0.822 | 0.560 |

## 3. `BLIND` Inference Summary (`60` Sites — Estimates Only, Zero Labels Touched)

| Region | Wave | Mean `p_present` (95% Site CI) |
| --- | --- | ---: |
| `CENTRAL` | `W0` | **`0.581`** (`[0.516, 0.643]`) |
| `CENTRAL` | `W1` | **`0.565`** (`[0.492, 0.631]`) |
| `CENTRAL` | `W2` | **`0.495`** (`[0.407, 0.570]`) |
| `CENTRAL` | `W3` | **`0.447`** (`[0.347, 0.536]`) |
| `NORTH` | `W0` | **`0.537`** (`[0.473, 0.598]`) |
| `NORTH` | `W1` | **`0.521`** (`[0.438, 0.599]`) |
| `NORTH` | `W2` | **`0.486`** (`[0.406, 0.569]`) |
| `NORTH` | `W3` | **`0.461`** (`[0.372, 0.547]`) |
| `SOUTH` | `W0` | **`0.542`** (`[0.460, 0.624]`) |
| `SOUTH` | `W1` | **`0.527`** (`[0.450, 0.599]`) |
| `SOUTH` | `W2` | **`0.535`** (`[0.458, 0.608]`) |
| `SOUTH` | `W3` | **`0.509`** (`[0.439, 0.572]`) |

## 4. Assumptions, Uncertainty & Scientific Limitations

- **Observation aggregation:** Within a wave, repeated visits contribute conditionally independent Bernoulli log-likelihood terms $\log L_t(z)$ given $(z_{i,s,t}, x_{i,s,t,j})$. Zero-effort, missing-effort, and invalid-score visits contribute `0.0` (no information, never absence).
- **Uncertainty:** Per-record `uncertainty` is the exact Bernoulli posterior standard deviation $\sqrt{p(1-p)}$; regional wave CIs use site-cluster bootstrap (`B=500`, `seed=42`).
- **Non-causal safeguard:** Firmware (`F1`/`F2`) associations are statistical adjustments, NOT causal proofs. Occupancy probability is NOT animal abundance.
- **No `BLIND` tuning / accuracy:** `BLIND` estimates are strictly forward inference using the CAL-trained model.
