# ARANYA Mission 12 — Stage 5.2 Production Bootstrap Validation (`B = 200`)

- **Branch:** `m12/ghost-intelligence` (not pushed; `main`, Mission 02, Stages 1–4, and `ghost_stage5_1_validation_report.md` untouched)
- **Production bootstrap config:** **`B = 200`**, `seed = 42`, site-level resampling with replacement, unique pseudo-`site_id` (`f"{sid}__b{draw_i}"`), full refit of Model A, Model B, $\psi_0$, $\phi$, and $\gamma$ inside every replicate
- **CAL evaluation:** strictly out-of-bag (`0` in-bag leakage)
- **BLIND inference:** all `200` replicates strictly out-of-sample (`0` BLIND labels accessed)
- **Terminology:** `monitoring_information` documented explicitly as **`log_likelihood_evidence_contrast`** ($\sum_j |\log L_{t,j}(1) - \log L_{t,j}(0)|$), **NOT** KL divergence. Uncertainty components are **never** combined into a single total uncertainty score.

---

## 1. Bootstrap Convergence Comparison (`B = 25` vs `B = 100` vs `B = 200`)

| `B` | BLIND Mean Param SD | BLIND p95 Param SD | BLIND Mean 95% CI Width | `r`(SD vs `B=200`) | Threshold-Stable (`≥90%`) | Expected `CAL` OOB Draws/Site |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `25` *(prior Stage 5)* | `0.02692` | `0.10359` | `0.09098` | `0.9823` | `88.12%` | `~9.2` |
| `100` *(Stage 5.1 audit)* | `0.02902` | `0.10814` | `0.10761` | `0.9978` | `87.58%` | `~36.8` |
| **`200` *(new production)*** | **`0.02905`** | **`0.10824`** | **`0.10979`** | **`1.0000`** | **`87.58%`** | **`~73.6`** |

## 2. Final `B = 200` Production Parameter Uncertainty Summary

| Partition | Records | Null `parameter_uncertainty` | Mean Param SD | p95 Param SD | Mean 95% CI Width | p95 95% CI Width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CAL` (OOB) | `2,400` | `0` | **`0.03246`** | **`0.11686`** | **`0.11837`** | **`0.42802`** |
| `BLIND` (OOS) | `2,400` | `0` | **`0.02905`** | **`0.10824`** | **`0.10979`** | **`0.41066`** |

- Regional `CAL` Param SD (`B=25 → B=200`): `CENTRAL` `0.0291 → 0.0319`, `NORTH` `0.0318 → 0.0345`, `SOUTH` `0.0268 → 0.0310`.
- Regional `BLIND` Param SD (`B=25 → B=200`): `CENTRAL` `0.0288 → 0.0298`, `NORTH` `0.0287 → 0.0313`, `SOUTH` `0.0233 → 0.0260`.

## 3. CAL Threshold Validation & Status Distribution (`thr_low = 0.35`, `thr_high = 0.65`)

- **Decisive coverage:** **`92.58%`** (`2,222 / 2,400`) · **High-prob precision (`p ≥ 0.65`):** **`0.9539`** (`n=1,063`) · **Low-prob NPV (`p < 0.35`):** **`0.9293`** (`n=1,159`)
- **Classification stability across `B=200`:** **`87.58%`** of `BLIND` records show `≥90%` agreement; `12.42%` sit near `0.35`/`0.65`.

| Status | `CAL` (`2,400`) | `BLIND` (`2,400`) |
| --- | ---: | ---: |
| `likely_persisting` | `1,025` | `1,100` |
| `likely_local_loss` *(NOT confirmed extinction)* | `707` | `684` |
| `ghost_report_suspect` | `452` | `427` |
| `unresolved` | `178` | `141` |
| `silent_survivor_suspect` | `38` | `48` |

## 4. Scientific Limitations

1. **Conditional independence:** Observation miss risk and false-report risk assume repeated visits within a wave are conditionally independent given $(z_{i,s,t}, x_{i,s,t,j})$.
2. **Two-specification model sensitivity:** `abs(p_habitat - p_compact)` does not cover full structural model uncertainty.
3. **Non-causal firmware associations & synthetic data:** `is_synthetic = True` preserved on all `4,800` records; occupancy is not abundance; suspected local losses are never confirmed extinctions.
4. **No `BLIND` labels accessed:** `BLIND` outputs are strictly forward inference.

## 5. Regression Test Results

- `.\.venv\Scripts\python.exe -m pytest -q`: **`90 passed in 16.22s`** (`82` Mission 02 + `8` Mission 12 tests).
- Protected outputs (`Mission 02`, `Stages 1–4`, `ghost_stage5_1_validation_report.md`): **0 modifications**.
