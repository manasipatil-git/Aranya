# ARANYA Mission 12 — Stage 5.1 Scientific Validation & Uncertainty Robustness Audit

- **Branch:** `m12/ghost-intelligence` (uncommitted pending review; original Stage 5 commit `65f8e14` preserved untouched)
- **BLIND occupancy labels accessed?** **`False`**
- **Mission 02 / Stages 1–4 / original `ghost_ledger_report.md` modified?** **`False`**
- **Audit Decision:** **`CONDITIONAL PASS`** *(scientifically sound methodology, zero leakage, exact math verified; `B=25` production bootstrap underestimates 95% CI width by `~17%` and terminology of `monitoring_information` corrected from "KL-style" to `log_likelihood_evidence_contrast` — upgrade to `B=100` or `B=200` recommended before Stage 6).*

---

## 1. Part 1 — Bootstrap Methodology & Stability Audit (`B = 25, 50, 100, 200`)

### Implementation Inspection (`src/ghost/ghost_ledger.py`)
1. **Resampling:** `60` `CAL` sites sampled with replacement (`seed=42`); unique pseudo-`site_id` (`f"{sid}__b{draw_i}"`) prevents duplicate MultiIndex collisions during ecological transition pairing.
2. **Full pipeline refitted?** **Yes** — Model A ($p_{11}$), Model B ($p_{10}$), initial occupancy ($\psi_0$), persistence ($\phi$), and colonisation ($\gamma$) are ALL refitted inside every replicate.
3. **CAL out-of-bag:** Predictions are generated strictly on sites absent from the bootstrap sample (`oob_sites`). Zero in-bag leakage.
4. **BLIND predictions:** All `B` replicates are 100% out-of-sample (trained on `CAL` only).
5. **Key alignment:** Consistent `(site_id, species_id, wave)` tuple keys throughout (`0` nulls on both `CAL` and `BLIND`).
6. **Replicate statistics:** `parameter_uncertainty` = sample SD (`ddof=1` when `n >= 3`); `bootstrap_interval_lower/upper` = empirical `2.5% / 97.5%` quantiles.

### Empirical Stability Experiment (`B = 25 → 200`, Same Model & `seed=42`)

| `B` | Runtime | BLIND mean Param SD | BLIND p95 Param SD | Mean 95% CI Width | MAE(SD vs `B=200`) | `r`(SD, `B=200`) | MAE(CI endpt vs `B=200`) | Thresh-Stable (`≥90%`) | Expected `CAL` OOB draws/site |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `25` *(current)* | `38.5s` | `0.02692` | `0.10359` | **`0.09098`** | `0.00395` | `0.9823` | `0.01155` | `88.12%` | **`~9.2`** |
| `50` | `73.0s` | `0.02782` | `0.10454` | `0.09851` | `0.00265` | `0.9918` | `0.00792` | `87.88%` | `~18.4` |
| **`100`** | `151.8s` | **`0.02902`** | **`0.10814`** | **`0.10761`** | **`0.00135`** | **`0.9978`** | **`0.00410`** | `87.58%` | **`~36.8`** |
| **`200`** | `312.9s` | **`0.02905`** | **`0.10824`** | **`0.10979`** | `0.00000` | `1.0000` | `0.00000` | `87.58%` | **`~73.6`** (`min=53, med=75, max=93`) |

- **Finding:** `B=25` systematically underestimates mean 95% CI width by **`17.1%`** (`0.0910` vs `0.1098`) and yields only `~9.2` `CAL` OOB draws/site (too coarse for smooth `2.5%/97.5%` quantiles).
- **Recommended final production `B`:** **`B = 200`** (preferred; `~5.2 min` CPU, `min=53` `CAL` OOB draws/site) or **`B = 100`** (acceptable fast option; `r = 0.9978`, `~2.5 min`). **Production config was NOT silently altered.**

---

## 2. Part 2 — Two-Specification Model Sensitivity Audit

- **Exact difference between specifications:**
  - `species_region_habitat` (primary): ecological state models ($\psi_0, \phi, \gamma$) include `species_id`, `region`, plus `6` habitat covariates (`canopy_fraction_clean`, `fragmentation_clean`, `disturbance_index_clean`, `water_availability_clean`, `elevation_m`, `initial_isolation`).
  - `compact_species_region` (alternative): `species_id` + `region` only.
  - Both share the exact same Stage 3 `interaction, C=0.1` observation models.
- **Accurate label:** `model_sensitivity = abs(p_habitat - p_compact)` is strictly a **two-specification model sensitivity** — it does **NOT** capture full structural model uncertainty (e.g., alternative observation-model families, random-effect site intercepts, or correlated-error models).

---

## 3. Part 3 — Observation-Risk Assumptions & Terminology Correction

- `estimated_miss_risk` = $\prod_{j \text{ valid}}(1 - p_{11,j})$ (`1.0` if zero valid visits)
- `estimated_false_report_risk` = $1 - \prod_{j \text{ valid}}(1 - p_{10,j})$ (`0.0` if zero valid visits)
- **Conditional independence assumption:** Repeated visits within a `(site, species, wave)` are treated as conditionally independent given $(z_{i,s,t}, x_{i,s,t,j})$. Shared firmware (`F1`/`F2`), site acoustic background, weather persistence, or camera placement could induce correlated errors, making true variance wider and `estimated_false_report_risk` / `estimated_miss_risk` approximations.
- **Terminology correction (minimal fix applied to `ghost_ledger.py` docstring):** `monitoring_information` computes $\sum_j |\log L_{t,j}(z=1) - \log L_{t,j}(z=0)|$, which is a **`log_likelihood_evidence_contrast`**, **NOT** a true Kullback–Leibler divergence $\mathbb{E}_{p}[\log(p_{11}/p_{10})]$. Underlying numeric column values remain unchanged for Stage 5 compatibility.

---

## 4. Part 4 — Classification Threshold Audit (`0.35 / 0.65`, `CAL` OOF Only)

Independent recomputation from `outputs/ghost/occupancy_estimates_cal.csv` + `reference_occupancy.csv` (`0` `BLIND` labels touched):

| Scope | `n` | Decisive Coverage | High-Prob Precision (`p >= 0.65`) | Low-Prob NPV (`p < 0.35`) |
| --- | ---: | ---: | ---: | ---: |
| **Overall `CAL`** | `2,400` | **`92.58%`** (`2,222`) | **`0.9539`** (`n=1,063`) | **`0.9293`** (`n=1,159`) |
| `CENTRAL` | `800` | `92.50%` | `0.9489` | `0.9337` |
| `NORTH` | `800` | `91.63%` | `0.9548` | `0.9202` |
| `SOUTH` | `800` | `93.63%` | `0.9573` | `0.9345` |

- **Bootstrap classification stability (`B=200`):** **`87.58%`** of `BLIND` records show `>=90%` agreement across replicates; **`12.42%`** sit near the `0.35` / `0.65` decision boundaries (appropriately handled via `unresolved` / uncertainty fields).
- **Zero confirmed-extinction claims** verified across all `4,800` ledger records.

---

## 5. Part 5 — Data Integrity & Regression Verification

- **Mission 02, Stages 1–4, and original `outputs/ghost/ghost_ledger_report.md`:** Unchanged.
- **CAL / BLIND separation:** `60` / `60` strictly disjoint; `0` `BLIND` labels accessed.
- **Ledger integrity:** `4,800` total records (`2,400` `CAL` + `2,400` `BLIND`), `0` duplicate `(site, species, wave)` keys, all probabilities in `[0, 1]`, `is_synthetic=True` intact on all rows.
- **Full pytest suite (`Mission 02 + Mission 12`):** Reported in turn summary.

---

## 6. Remaining Limitations & Recommended Production Configuration

1. **Upgrade bootstrap `B` from `25` → `200`** (or `100`) upon approval so 95% intervals and `CAL` OOB tails converge smoothly.
2. **Rename column `monitoring_information` → `log_likelihood_evidence_contrast`** in any future Stage 6 dashboard/display layer (keeping CSV backward-compatible or versioned).
3. **Correlated visit errors** under shared firmware/weather/site conditions are not modelled by the conditionally independent Bernoulli emission likelihood.
4. **Two-specification model sensitivity** covers habitat-vs-compact only, not full structural model uncertainty.
5. **Final Audit Decision:** **`CONDITIONAL PASS`** — ready to proceed to Stage 6 once you decide whether to re-run Stage 5 with `B=100`/`B=200` or keep `B=25` documented with this Stage 5.1 caveat.
