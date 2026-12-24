# ARANYA — Mission 12 — Stage 6.2 Scientific Corrections & Validation Report

**Branch:** `m12/ghost-intelligence` (`HEAD` = `a0582c5fde62344e3b2c027ad829738c274278c5`)  
**Stage 6.1 audit report:** Preserved unchanged at `outputs/ghost/ghost_stage6_1_validation_report.md`  
**Mission 02 & Stages 1–5 modified:** **`False`** (`git diff --stat` is empty)  
**BLIND occupancy labels accessed:** **`False`** (`0` reads of BLIND rows from `reference_occupancy.csv`)  
**Production SSI values modified:** **`False`** (SHA-256 bit-for-bit identical before and after Stage 6.2)  
**Committed / pushed / merged:** **`False`** (awaiting user approval)  
**Decision:** **`PASS`** (with documented non-causal and frozen-occupancy scope limits below)

---

## 1. Corrections Implemented

| Stage 6.1 Finding | Stage 6.2 Correction | Where Implemented |
| --- | --- | --- |
| **Frozen occupancy mislabelled as replay** | Explicitly reframed as **`monitoring_condition_sensitivity_frozen_occupancy`** (`posterior_recomputed = False`). Renamed CSV columns to `frozen_stage4_occ_mean`, `observed_raw_report_rate`, `model_implied_det_rate`, `delta_vs_model_implied_d_pp`; added `analysis_type`, `posterior_recomputed`, and `scenario_scope`. | `src/ghost/monitoring_replay.py`, `outputs/ghost/monitoring_replay_{cal,blind}.csv`, `outputs/ghost/ghost_stage6_monitoring_report.md` |
| **Unsupported Scenario `B` `SOUTH W2–W3` printed in summary table (`-3.7 pp`)** | Replaced `SOUTH` Scenario `B` `W3 − W0` in both `CAL` and `BLIND` trend tables with **`N/A (extrapolated)`**. Added dedicated *Excluded Extrapolated Cells* table preserving all `4` flagged rows (`CAL/BLIND SOUTH W2/W3`, `extrapolated_no_f1_overlap_in_wave`). | `src/ghost/monitoring_replay.py`, `outputs/ghost/ghost_stage6_monitoring_report.md` |
| **Scenario `C` worded like complete effort equalisation** | Renamed scenario `equalised_effort` → **`valid_visit_effort_ratio_standardised`** (`scenario_scope = valid_visit_effort_ratio_only_excludes_zero_effort`). Explicitly documented that `effort_ratio = 0.6875` applies **only to already-valid visits** and does **not** restore missing or zero-effort surveys. | `src/ghost/monitoring_replay.py`, `outputs/ghost/ghost_stage6_monitoring_report.md` |
| **Unused MC fallback hard-coded `50:50` regardless of `prior_p`** | Replaced unweighted `np.mean(h_all)` with **unbiased prior-weighted stratified estimator** `prior_p * np.mean(h_all[:n1]) + (1.0 - prior_p) * np.mean(h_all[n1:])` (`n1 = mc_samples // 2`, `n0 = mc_samples - n1`), plus explicit `degenerate_prior` guard (`prior_p <= 0` or `>= 1`) and `mc_samples >= 2` validation. Exact `2^K` enumeration branch left untouched. | `src/ghost/sensor_shadow_index.py`, `tests/test_ghost_stage6_monitoring.py` |
| **Quantity & caveat clarity in Stage 6 report** | Updated report to cleanly separate **Observed Raw (`y`)**, **Frozen Stage 4 Occ**, **Model-Implied D/A/B/C**, **Joint Shift (`D − A`)**, **Excluded Extrapolated Cells**, and exact mathematical rationale for holding occupancy frozen. Preserved `ghost_stage6_1_validation_report.md` unchanged. | `outputs/ghost/ghost_stage6_monitoring_report.md` |

---

## 2. Was Genuine Posterior Replay Achieved?

**No — intentionally NOT fabricated.**

Holding Stage 4 ecological occupancy posteriors frozen (`posterior_recomputed = False`) is the **only mathematically valid** choice on this dataset for two reasons:

1. **Mismatched-likelihood fallacy on observed outcomes:** Conditioning observed detector outcomes $y^{(D)}$ (e.g., `SOUTH W2–W3` generated under `F2`, `p10 ≈ 0.108`) on counterfactual `F1` observation likelihoods (`p10 ≈ 0.021`) inside Stage 4's HMM treats `F2` false positives as genuine `F1` detections and **wrongly inflates** inferred occupancy.
2. **Forward-simulation prior tautology:** Forward-simulating synthetic outcomes $y^{(s)} \sim P(y \mid z \sim P_{\text{Stage 4}}, x^{(s)})$ and re-inferring $P(z \mid y^{(s)}, x^{(s)})$ under that same assumed prior recovers the prior's own mean when averaged over simulated draws ($\mathbb{E}_{z, y^{(s)}}[P(z \mid y^{(s)}, x^{(s)})] = P_{\text{Stage 4}}(z)$). That does **not** reproduce site-specific posteriors conditioned on actual observations $y^{(D)}$ — individual simulated draws only fluctuate around the assumed prior with variance governed by $x^{(s)}$.

Accordingly, Stage 6 reports **monitoring-condition sensitivity analysis** — how *model-implied detection rates* shift across standardised observation covariates when Stage 4 occupancy is held fixed.

---

## 3. Monte Carlo Fallback Verification (`prior_p = 0.2, 0.5, 0.8`)

Tested on a synthetic `K = 8` heterogeneous cell (`M = 2,000`, `max_exact_k = 4` to force MC fallback, `25` seeds `100..124`, deterministic reproducibility check at `seed = 42`):

| `prior_p` | Exact `2^8` `SSI` | MC `seed=42` | 25-Seed MC Mean | Bias (`MC − Exact`) | Previous Biased MC (Stage 6.1) |
| ---: | ---: | ---: | ---: | ---: | --- |
| `0.2` | `0.102120` | `0.099904` | `0.102116` | **`-0.000004`** | `+0.0312` *(fixed!)* |
| `0.5` | `0.101555` | `0.099873` | `0.101036` | **`-0.000519`** | — |
| `0.8` | `0.116805` | `0.114533` | `0.116192` | **`-0.000613`** | — |

Exact seed reproducibility confirmed (`mc_a["ssi"] == mc_b["ssi"]`) for all three priors. Production SSI outputs remain **100% `exact_enumeration` (`4,800 / 4,800`, `0` MC fallback)**.

---

## 4. Production SSI Bit-for-Bit Invariance Proof

SHA-256 checksums compared before and after Stage 6.2 edits and Stage 6 re-execution:

- `outputs/ghost/sensor_shadow_cal.csv`: `5AE5B6B70FEB062F6D7F364FAFB4D5C7ADCBAEDE292E211EE387A2119D844914` — **UNCHANGED**
- `outputs/ghost/sensor_shadow_blind.csv`: `AF3916051E3385C2BBBAC46A1A241835336C87D83B71814DFED28E8B44D0DB6D` — **UNCHANGED**

---

## 5. Regression & Safeguard Verification

- **Full test suite (`.\.venv\Scripts\python.exe -m pytest -q`):** **`95 passed in 14.42s`** (`82` Mission 02 + `13` Mission 12 tests; `+3` new parametrized MC-fallback tests).
- **Mission 02 & Stages 1–5 untouched:** `git diff --stat` is **empty** (`0` modified tracked files).
- **Partition isolation & zero BLIND leakage:** `60` `CAL` / `60` `BLIND`, `0` overlapping sites, `occupied` column absent from all Stage 6 outputs, zero BLIND occupancy labels accessed.
- **Synthetic tagging & non-causal flag:** `100%` `is_synthetic == True` across all `4,800` SSI rows and `96` replay rows; `100%` `is_causal_estimate == False` and `posterior_recomputed == False` across all `96` replay rows.
- **Stage 6.1 report preserved:** `outputs/ghost/ghost_stage6_1_validation_report.md` untouched.

---

## 6. Remaining Scientific Limitations

1. **Frozen occupancy:** Scenarios `A`–`D` are monitoring-condition sensitivity diagnostics, not counterfactual ecological occupancy estimates.
2. **Non-causal & confounded design:** `F2`, wave, region, and time of day are observationally confounded (`F2` is `night`-only in `CENTRAL`/`NORTH` and `100%` of `SOUTH W2–W3`).
3. **Excluded extrapolations:** `SOUTH W2–W3` Scenario `B` cells have zero contemporaneous `F1` overlap (`N/A (extrapolated)` in summary tables; flagged in CSVs).
4. **Scenario `C` scope:** Equalises continuous `effort_ratio` on already-valid visits only; does not restore missing or zero-effort surveys.
5. **Scenario `A` bundling:** Jointly shifts 5 covariates (`firmware`, `noise`, `obstruction`, `rain`, `effort_ratio`); `D − A` does not isolate firmware alone.
6. **In-sample `CAL` observation model:** Stage 3 `Model A`/`B` in Stage 6 are fitted on full `CAL` (in-sample for `CAL`, out-of-sample for `BLIND`).
7. **Conditional independence:** Exact SSI enumeration assumes repeated visits within a wave are conditionally independent given $(z, x)$.
8. **Unused exact-branch `np.exp`:** Safe up to `K <= 12` (`~1e-72` min likelihood); switch to log-sum-exp if `max_exact_k` is ever increased substantially.

---

## 7. Complete Working-Tree Changes (Uncommitted)

**Modified tracked files:** `0`  
**New uncommitted files (`11` Stage 6 / 6.1 / 6.2 files):**
1. `src/ghost/sensor_shadow_index.py`
2. `src/ghost/monitoring_replay.py`
3. `scripts/run_ghost_stage6_monitoring.py`
4. `tests/test_ghost_stage6_monitoring.py`
5. `outputs/ghost/monitoring_replay_cal.csv`
6. `outputs/ghost/monitoring_replay_blind.csv`
7. `outputs/ghost/sensor_shadow_cal.csv`
8. `outputs/ghost/sensor_shadow_blind.csv`
9. `outputs/ghost/ghost_stage6_monitoring_report.md`
10. `outputs/ghost/ghost_stage6_1_validation_report.md` *(preserved unchanged)*
11. `outputs/ghost/ghost_stage6_2_validation_report.md` *(this report)*

*(Pre-existing untracked local directories `backups/baseline_v1/` and `data/ghost/` remain untouched and excluded from commits.)*
