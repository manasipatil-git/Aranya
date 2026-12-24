# ARANYA — Mission 12 — Stage 6.1 Scientific Validation Report

**Audit target:** Uncommitted Stage 6 (`src/ghost/sensor_shadow_index.py`, `src/ghost/monitoring_replay.py`, `scripts/run_ghost_stage6_monitoring.py`, `tests/test_ghost_stage6_monitoring.py`, and generated `outputs/ghost/` deliverables)  
**Branch:** `m12/ghost-intelligence` (`HEAD` = `a0582c5fde62344e3b2c027ad829738c274278c5`)  
**BLIND occupancy labels accessed:** **`False`** (`0` reads of BLIND rows from `reference_occupancy.csv`)  
**Code or previous-stage outputs modified:** **`False`** (strictly read-only audit)  
**Decision:** **`CONDITIONAL PASS`**

> **Summary:** The Sensor Shadow Index (SSI) math, exact `2^K` enumeration across all `4,800` production records, `CAL`/`BLIND` isolation, traceability, synthetic tagging, and `92/92` regression tests **all pass**. The decision is **`CONDITIONAL PASS`** rather than unconditional `PASS` because: (1) Monitoring Replay holds Stage 4 occupancy posteriors **frozen** rather than recomputing counterfactual occupancy; (2) Scenario `B` (`SOUTH W2–W3`, including the `-3.7 pp` `W3 − W0` figure printed in the Stage 6 summary table) lacks contemporaneous `F1` overlap and must be excluded from validated conclusions; (3) Scenario `C` equalises continuous `effort_ratio` on already-valid visits only, not missing/zero-effort surveys; (4) Scenario `A` bundles five covariates simultaneously; and (5) the unused Monte Carlo fallback branch hard-codes 50:50 stratification regardless of `prior_p`.

---

## 1. SSI Mathematical Validation (`sensor_shadow_index.py`)

Verified independently against a pure-Python `itertools.product` brute-force exact enumerator across **12 test cases** covering zero visits, exact `{0, 1}` boundaries, uninformative sensors (`p11 == p10`), noisy sensors, false-positive-heavy sensors, inverted sensors (`p11 < p10`), heterogeneous multi-visit cells (`K = 2, 4, 6`), extreme low probabilities, mixed `{0, 1}` boundaries, and a non-neutral prior (`prior_p = 0.2`).

- **Prior & baseline entropy:** Default `prior_p = 0.5`; prior entropy $H_0 = 1.000000$ bit.
- **Exact posterior entropy formula:**
  $$\text{SSI} = \frac{\sum_{y \in \{0,1\}^K} P(y) \, H_2\!\big(P(z=1 \mid y)\big)}{H_2(\text{prior\_p})}, \qquad P(y) = \pi \prod_j p_{11,j}^{y_j}(1-p_{11,j})^{1-y_j} + (1-\pi)\prod_j p_{10,j}^{y_j}(1-p_{10,j})^{1-y_j}$$
- **Independent agreement:**

| Test Case | `p11` / `p10` | `prior` | Brute-Force `SSI` | Impl `SSI` | `|diff|` | `sum P(y)` | `miss_risk` | `fp_risk` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero_visits` | `[]` / `[]` | `0.5` | `1.000000` | `1.000000` | `0.00e+00` | `1.000000000000` | `1.000000` | `0.000000` |
| `single_perfect_exact_0_1` | `[1.0]` / `[0.0]` | `0.5` | `0.000000` | `0.000021` | `2.10e-05`* | `1.000000000000` | `0.000001` | `0.000001` |
| `single_uninformative` | `[0.4]` / `[0.4]` | `0.5` | `1.000000` | `1.000000` | `0.00e+00` | `1.000000000000` | `0.600000` | `0.400000` |
| `single_noisy` | `[0.8]` / `[0.1]` | `0.5` | `0.602687` | `0.602687` | `3.90e-07` | `1.000000000000` | `0.200000` | `0.100000` |
| `single_fp_heavy` | `[0.5]` / `[0.45]` | `0.5` | `0.998191` | `0.998191` | `3.48e-07` | `1.000000000000` | `0.500000` | `0.450000` |
| `single_inverted_p11_lt_p10` | `[0.1]` / `[0.8]` | `0.5` | `0.602687` | `0.602687` | `3.90e-07` | `1.000000000000` | `0.900000` | `0.800000` |
| `two_mixed` | `[0.8, 0.3]` / `[0.05, 0.25]` | `0.5` | `0.519487` | `0.519487` | `5.37e-08` | `1.000000000000` | `0.140000` | `0.287500` |
| `four_heterogeneous` | `K=4` mixed | `0.5` | `0.203443` | `0.203443` | `9.76e-08` | `1.000000000000` | `0.012000` | `0.322840` |
| `six_realistic` | `K=6` mixed | `0.5` | `0.153757` | `0.153757` | `1.85e-07` | `1.000000000000` | `0.003396` | `0.298120` |
| `extreme_low_probs` | `[1e-8, 1e-7]` / `[1e-9, 1e-8]` | `0.5` | `1.000000` | `1.000000` | `3.39e-08` | `1.000000000000` | `0.999998` | `0.000002` |
| `extreme_boundary_0_1_mixed` | `[0.0, 1.0]` / `[0.0, 0.0]` | `0.5` | `0.000000` | `0.000021` | `2.10e-05`* | `1.000000000000` | `0.000001` | `0.000002` |
| `non_neutral_prior_0.2` | `[0.8, 0.6]` / `[0.1, 0.05]` | `0.2` | `0.459575` | `0.459575` | `8.34e-08` | `1.000000000000` | `0.080000` | `0.145000` |

*\*Exact boundary `{0, 1}` difference of `2.10e-05` is solely from deliberate probability clipping to `[1e-6, 1 - 1e-6]`. All interior-probability cases agree to `<= 3.90e-07` (rounding to 6 decimals).*

- **Monotonicity & false-positive checks:**
  - Base (`p11=0.7, p10=0.05, K=2`): `SSI = 0.406660`, `miss_risk = 0.0900`, `fp_risk = 0.0975`.
  - Higher FP (`p10=0.25, K=2`): `SSI = 0.726096` (worse ↑), `fp_risk = 0.4375`.
  - Lower true detection (`p11=0.3, K=2`): `SSI = 0.837410` (worse ↑), `miss_risk = 0.4900`.
  - More informative visits (`K=4`): `SSI = 0.184326` (better ↓), `MIG = 0.815674`.
- **Production sanity across all `4,800` records:**
  - `0` NaN `SSI` or `MIG` values; `0` rows outside `[0, 1]`.
  - `max |SSI + MIG - 1| = 0.000000`.
  - `0` rows with `mean_p11 <= mean_p10` (`mean_p11 ∈ [0.0694, 0.5360]`, `mean_p10 ∈ [0.0138, 0.1585]`).

---

## 2. Exact Enumeration vs Monte Carlo Counts (`4,800` Production Records)

- **`exact_enumeration`: `4,800 / 4,800` (`100.0%`)**
- **Monte Carlo fallback (`mc_2000`): `0 / 4,800` (`0.0%`)**
- **`exact_zero_visits` (`K = 0`): `0 / 4,800` (`0.0%`)**
- **Usable visit count range:** **`min K = 5`, `max K = 12`**

| `K` (`n_usable_visits`) | `5` | `6` | `7` | `8` | `9` | `10` | `11` | `12` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Record count | `1` | `3` | `50` | `211` | `541` | `1,039` | `1,621` | `1,334` | **`4,800`** |

**Unused Monte Carlo fallback verification (synthetic stress test at `K = 8`, `M = 2,000`):**
- Exact reference (`max_exact_k = 12`): `0.101555`.
- MC `seed = 42`: replicate 1 = `0.099873`, replicate 2 = `0.099873` (**deterministic & reproducible**).
- MC across 20 seeds (`100..119`): mean = `0.101080`, SD = `0.004752`, max `|err|` = `0.008244`.
- **Defect identified in unused MC branch (non-production):** Lines `82–83` of `sensor_shadow_index.py` draw `half = mc_samples // 2` from `z=1` and `mc_samples - half` from `z=0` regardless of `prior_p`. For the production default `prior_p = 0.5` and even `mc_samples = 2000`, this is unbiased stratified sampling; however, passing `prior_p != 0.5` introduces bias (tested at `prior_p = 0.2`: exact = `0.102120` vs MC 20-seed mean = `0.133299`, bias = `+0.0312`).

---

## 3. Numerical Stability Findings

- **Exact `K = 12` extremes verified:**
  - Uninformative `(1e-6, 1e-6)` × `12` → `SSI = 1.0`, `MIG = 0.0`, `miss_risk = 0.999988`, `false_report_risk = 0.000012`.
  - Near-perfect `(1 - 1e-6, 1e-6)` × `12` → `SSI = 0.0`, `MIG = 1.0`, `miss_risk = 0.0`, `false_report_risk = 0.000012`.
- **Non-production stability note:** Exact enumeration computes `l1 = np.exp(log_l1)` directly instead of log-sum-exp. For `K <= 12` and `[1e-6, 1 - 1e-6]` clipping, the smallest possible likelihood is `exp(12 * ln(1e-6)) ≈ 1e-72` (safely above float64 subnormal `~5e-324`). If `max_exact_k` is ever raised substantially, switch to `logaddexp` (already used in the MC branch).
- **Non-production boundary note:** Passing `prior_p = 0.0` or `1.0` clips `h_prior` to `H_2(1e-15) ≈ 4.98e-14`, which is guarded only by `max(h_prior, 1e-12)`. Not reachable in production (`prior_p = 0.5`).

---

## 4. Monitoring Replay Scenario Methodology (`monitoring_replay.py`)

All four scenarios run using a single frozen `CAL`-trained Stage 3 `Model A` (`p11`) and `Model B` (`p10`) (`include_interactions=True, C=0.1`, fitted on all `n = 25,653` valid `CAL` observations; `0` `BLIND` labels touched).

| Scenario | Code | Covariates Modified | Covariates Held Observed | Key Methodological Qualification |
| --- | :---: | --- | --- | --- |
| Observed (unstandardised) | `D` | None | All observed covariates | `expected_sim_det_rate` is **model-implied**, not raw `y` mean (differs from `raw_detector_report_rate` by up to `1.51 pp` on `CAL CENTRAL W1`). |
| `W0` conditions standardised | `A` | `firmware`, `noise_index_clean`, `obstruction_index_clean`, `rain_index_clean`, `effort_ratio` replaced with `CAL W0` mode/median within each of the `18` `(region, modality, time_of_day)` strata (`0` missing keys) | `modality`, `time_of_day`, site/species static traits, and visit counts | **Joint 5-covariate shift** — `D − A` cannot isolate firmware alone and is **not** causal. |
| `F1` firmware standardised | `B` | `firmware = "F1"` (and interaction terms `f2_x_night`, `f2_x_dawn` recomputed) | Noise, obstruction, rain, `effort_ratio`, `modality`, `time_of_day`, site/species static traits | `SOUTH W2–W3` lack contemporaneous `F1` overlap (`extrapolated_no_f1_overlap_in_wave`). Also `W0–W1` have `0` `F2` anywhere, so `B == D` there. |
| Equalised effort | `C` | `effort_ratio = 0.687500` (`CAL` median valid `effort_ratio`) | Firmware, noise, obstruction, rain, `modality`, `time_of_day`, visit counts | Equalises continuous `effort_ratio` on **already-valid visits only**; does **not** restore missing or zero-effort surveys (e.g., `NORTH W2–W3` missingness spike). |

---

## 5. Posterior Recomputation Verification

**Direct finding: Ecological occupancy posteriors are NOT recomputed in Stage 6.**

Line `156` of `src/ghost/monitoring_replay.py` computes:
$$\text{sim\_det\_prob}_{i}^{(s)} = \hat{p}_{\text{present},i}^{\text{Stage 4 frozen}} \cdot \hat{p}_{11,i}^{(s)} + \left(1 - \hat{p}_{\text{present},i}^{\text{Stage 4 frozen}}\right) \cdot \hat{p}_{10,i}^{(s)}$$

Verified across all `96` replay rows (`48 CAL + 48 BLIND`):
- `max nunique(estimated_occ_mean)` across scenarios `A, B, C, D` within every `(partition, region, wave)` = **`1`** (Stage 4 posteriors are strictly frozen).
- `max nunique(raw_detector_report_rate)` across scenarios `A, B, C, D` within every `(partition, region, wave)` = **`1`** (observed `g["y"].mean()` is copied identically into every scenario row).
- **`delta_vs_observed_pp`** measures the difference between scenario `s` and Scenario `D`'s *model-implied* expected detection rate — **not** a change in raw reports and **not** a change in recomputed occupancy.
- **Note on `CAL` fit:** `Model A`/`B` are fitted on full `CAL` (in-sample for `CAL` replay diagnostics, out-of-sample for `BLIND`).

*Proper scientific interpretation:* Replay scenarios measure **model-implied observation-rate sensitivity** under standardised covariates while holding Stage 4 occupancy fixed. They do **not** estimate counterfactual ecological occupancy trajectories.

---

## 6. Extrapolation Audit (Scenario `B` — `SOUTH W2` & `W3`)

### Actual Firmware Counts (Valid Observations — Covariates Only, Zero `BLIND` Labels)

| Region | Wave | `CAL F1` | `CAL F2` | `BLIND F1` | `BLIND F2` | Scenario `B` Support Flag |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| `CENTRAL` | `W0` / `W1` | `2,275` / `2,253` | `0` / `0` | `2,229` / `2,249` | `0` / `0` | `supported` (`B == D`) |
| `CENTRAL` | `W2` / `W3` | `1,461` / `1,299` | `648` / `707` | `1,410` / `1,341` | `671` / `651` | `supported` *(night-only `F2`)* |
| `NORTH` | `W0` / `W1` | `2,180` / `2,211` | `0` / `0` | `2,195` / `2,260` | `0` / `0` | `supported` (`B == D`) |
| `NORTH` | `W2` / `W3` | `1,295` / `1,305` | `707` / `676` | `1,204` / `1,221` | `697` / `646` | `supported` *(night-only `F2`)* |
| `SOUTH` | `W0` / `W1` | `2,196` / `2,095` | `0` / `0` | `2,197` / `2,191` | `0` / `0` | `supported` (`B == D`) |
| **`SOUTH`** | **`W2` / `W3`** | **`0` / `0`** | **`2,134` / `2,211`** | **`0` / `0`** | **`2,180` / `2,164`** | **`extrapolated_no_f1_overlap_in_wave`** |

### Why `F1` Overlap Is Unavailable & Additional Confounding Nuance
- In `SOUTH`, `100%` of surveys (`240/240` per wave in `CAL`) switched from `F1` in `W0–W1` to `F2` in `W2–W3` — leaving **zero contemporaneous `F1` observations** in either `CAL` or `BLIND` in `SOUTH W2–W3`.
- All 4 affected rows (`CAL SOUTH W2/W3`, `BLIND SOUTH W2/W3`) are flagged `extrapolated_no_f1_overlap_in_wave` in `monitoring_replay_*.csv` (`46` supported / `2` extrapolated per partition).
- **Important nuance on `SOUTH` summary table:** Although `ghost_stage6_monitoring_report.md` includes an asterisk footnote (`*`), the table still prints `Scen B: -3.7 pp` for `SOUTH` (`W3 − W0`). Because `W3` is an extrapolated cell, **`SOUTH` Scenario `B` values (`W2/W3`, `delta_vs_observed_pp = -7.10/-6.63 pp` `CAL`, `-6.88/-6.48 pp` `BLIND`, and `W3 − W0 = -3.7 pp`) MUST be excluded from validated scientific conclusions.**
- **Additional design confounding noted:** In `CENTRAL` and `NORTH`, `F2` appears **exclusively at `night`** (`0` `dawn`/`day` `F2` observations in `CAL`); in `SOUTH`, `F2` appears across `dawn`/`day`/`night` in `W2–W3` while `F1` appears across `dawn`/`day`/`night` in `W0–W1`. Stage 3 `Model A`/`B` omit `region` and `wave` as explicit features, so `F1` predictions for `SOUTH W2–W3` rely on cross-wave extrapolation assuming wave-invariant firmware effects.

---

## 7. Scientific Conclusions That Remain Supported vs Unsupported

### Supported
1. **Exact SSI diagnostics:** Every `(site, species, wave)` (`4,800/4,800`) is computed via exact `2^K` enumeration (`K ∈ [5, 12]`), independently verified to `<= 3.90e-7` on interior probabilities, cleanly separating `miss_risk` and `false_report_risk`.
2. **Spatial & temporal monitoring shadow (`CAL` & `BLIND`):** Under frozen Stage 3 `p11`/`p10`, `NORTH` shows the sharpest degradation in monitoring informativeness (`CAL` SSI `0.325 → 0.712`, `BLIND` `0.350 → 0.711`), while `SOUTH` shows the highest cumulative false-report risk (`CAL` `0.503`, `BLIND` `0.483`), and `SP04` is the hardest-to-observe species (`CAL` mean SSI `0.648`).
3. **Supported non-causal covariate sensitivity:** On supported cells (`D` vs `A` joint `W0`-standardised observation conditions holding Stage 4 occupancy frozen), changing monitoring conditions induce substantial model-implied detection-rate shifts (`NORTH`: `-4.8 pp` `CAL` / `-4.3 pp` `BLIND`; `SOUTH`: `+3.2 pp` `CAL` / `+3.3 pp` `BLIND`).

### Unsupported / Excluded
1. **Any causal claim** about firmware upgrades (`F1` → `F2`).
2. **Treating `SOUTH` Scenario `B` `W2–W3` or `W3 − W0 = -3.7 pp`** as a validated estimate.
3. **Describing Scenario `A`/`B`/`C` as recomputed counterfactual ecological occupancy trajectories.**
4. **Treating Scenario `C`** as correcting for missing/zero-effort survey loss (it only adjusts continuous `effort_ratio` on valid visits).
5. **Any claim of BLIND occupancy accuracy** or universal scientific novelty.

---

## 8. Regression, Isolation & Integrity Verification

- **Full test suite (`.\.venv\Scripts\python.exe -m pytest -q`):** **`92 passed in 13.72s`** (`82` Mission 02 + `10` Mission 12 tests).
- **Mission 02 & Stages 1–5 untouched:** `git diff --stat` returned **empty** (`0` modified tracked files).
- **Partition isolation:** `60` `CAL` / `60` `BLIND`, `0` site overlap, `occupied` column absent from all Stage 6 outputs, zero `BLIND` occupancy labels accessed.
- **Traceability:** `4,800 / 4,800` unique `source_reference` values across `sensor_shadow_{cal,blind}.csv`; `96` replay rows (`48 CAL + 48 BLIND`) all tagged `is_causal_estimate = False`, `is_synthetic = True`.
- **Synthetic tagging:** `100%` `is_synthetic == True` across all `4,800` SSI rows and `96` replay rows.

---

## 9. Outstanding Limitations & Recommended Minor Hardening (Optional Before Commit)

1. In `ghost_stage6_monitoring_report.md`, consider replacing `SOUTH` Scenario `B`'s `-3.7 pp` cell with `N/A (extrapolated)` so the figure cannot be misread as validated.
2. In `sensor_shadow_index.py` (unused MC branch only), replace fixed `half = mc_samples // 2` with `rng.binomial(1, prior_p, size=mc_samples)` or stratified counts proportional to `prior_p` so non-neutral priors are unbiased if ever called.
3. Document explicitly in Stage 6 report/schema that Scenario `A`/`B`/`C` hold Stage 4 occupancy posteriors **frozen** and that Scenario `C` adjusts continuous `effort_ratio` on valid visits only.
4. *(Longer-term / optional)* Add a log-sum-exp exact enumeration path if `max_exact_k` is ever raised above `12`.

---

## 10. Final Audit Decision

**`CONDITIONAL PASS`** — Stage 6 is mathematically sound for its exact SSI outputs (`4,800/4,800` exact, `0` MC fallback) and passes all `92` tests and data-isolation checks. It may be committed **either** as-is accompanied by this Stage 6.1 validation report (enforcing the caveats in Section 7), **or** after applying the two minor documentation/MC hardening edits in Section 9.
