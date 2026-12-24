# ARANYA — Mission 12: The Ghost Population — Reproducibility Guide

**Branch:** `m12/ghost-intelligence`  
**Core mission:** Distinguish genuine wildlife occupancy trends from imperfect detection, false-positive reports, and changing monitoring design — then direct a `30`-unit field-verification expedition with exact integer optimisation.

> **Strict scientific safeguards:** Zero `BLIND` occupancy labels are accessed; `CAL` and `BLIND` (`60` sites each) stay strictly separated; all detector outputs remain tagged `is_synthetic = True`; occupancy is NOT abundance; firmware effects are NOT causal claims; and low estimated presence is NOT confirmed extinction.

---

## 1. Mission 12 Overview

| Stage | Module | Script | Primary Outputs |
| --- | --- | --- | --- |
| **1. Data Audit & Cleaning** | `src/ghost/audit_and_clean.py` | `scripts/run_ghost_stage1.py` | `cleaned_{surveys,detector_outputs,habitat_by_wave}.csv`, `data_inventory.csv`, `cleaning_audit.csv` |
| **1.1 Partition Manifest** | `src/ghost/partition.py` | `scripts/run_ghost_stage1_1_partition.py` | `site_partition_manifest.csv` (`60 CAL / 60 BLIND`, zero `occupied` read) |
| **2. Baselines & 5-Fold CV** | `src/ghost/baselines.py` | `scripts/run_ghost_stage2_baselines.py` | `baseline_results.csv`, `cross_validation_results.csv`, `regional_detection_trends.csv` |
| **3. Observation Models** | `src/ghost/observation_model.py` | `scripts/run_ghost_stage3_observation.py` | `true_detection_model_results.csv`, `false_positive_model_results.csv`, `calibration_plot_stage3.png` |
| **4. Dynamic Occupancy HMM** | `src/ghost/dynamic_occupancy.py` | `scripts/run_ghost_stage4_occupancy.py` | `occupancy_estimates_{cal,blind}.csv`, `regional_occupancy_trends.csv`, `dynamic_model_cv_results.csv` |
| **5 / 5.2 Ghost Ledger** | `src/ghost/ghost_ledger.py` | `scripts/run_ghost_stage5_ledger.py` | `ghost_ledger_{cal,blind}.csv` (`4,800` records, `B=200`, `seed=42`) |
| **6. SSI & Sensitivity** | `src/ghost/sensor_shadow_index.py`, `src/ghost/monitoring_replay.py` | `scripts/run_ghost_stage6_monitoring.py` | `sensor_shadow_{cal,blind}.csv`, `monitoring_replay_{cal,blind}.csv` |
| **7. Ghost Expedition Planner** | `src/ghost/field_verification_model.py`, `src/ghost/ghost_expedition.py` | `scripts/run_ghost_stage7_expedition.py` | `ghost_expedition_{plan,site_scores,sensitivity,baseline_comparison}.csv` |
| **8 / 9.1 Offline Dashboard** | `src/ghost/ghost_dashboard.py` | `scripts/run_ghost_dashboard.py` | Integrated 6-section Streamlit + Plotly offline platform |

---

## 2. Original Dataset Archive & SHA-256

- **Supplied archive filename:** `PS2_THE_GHOST_POPULATION_Datasets_Final.zip` (`493,895` bytes; stored externally outside Git — e.g. user `Downloads` folder).
- **Archive SHA-256:** `CC5DFDDE8E29BFEE61C97BD6EAFF807B1D61E50F390A42802FF867A7C0DB2FE6`

### Six Raw CSV Checksums (`data/ghost/raw/` — gitignored via `data/ghost/`)

| File | SHA-256 |
| --- | --- |
| `detector_outputs.csv` | `7CDED8799249D8C6F3E91D7465A6ABC9F460C066AED07A138A3755788ED5571B` |
| `habitat_by_wave.csv` | `99FCCDD016E7FE5A5DE703B2AD709F90E67BDDA6A861B4EFB64E1E825B48DB32` |
| `reference_occupancy.csv` | `93FCB9FC67D123F4667A9E9EB2506577B3841F2D72DBF3E8B5C46972290C69A9` |
| `sites.csv` | `C497D83131FD2AE5BF79D35074FB2FF6ADA4882632979D21D5DC4D6728F78B88` |
| `species.csv` | `20CC16B07183065CD8CEF8ED7DF0B6967784555C6F6FF7E0DD1DC664DC01796A` |
| `surveys.csv` | `BF04DC22FD0F18DD545D3288F7C13ECE713A0204D5F86F5252F60B65D0CCB911` |

---

## 3. Expected Directory Structure

```text
Aranya/
├── data/ghost/raw/                 # Local only (gitignored!) — 6 extracted raw CSVs
├── src/ghost/                      # Isolated Mission 12 Python package
├── scripts/run_ghost_*.py          # Deterministic stage runners & dashboard entrypoint
├── outputs/ghost/                  # Versioned CSV & Markdown deliverables
├── tests/test_ghost_*.py           # Automated regression & integrity tests
├── requirements-mission12.txt      # Exact pinned Mission 12 dependencies
└── docs/mission12_reproducibility.md
```

---

## 4. Python Version, Dependencies & Installation

- **Tested runtime:** Python **`3.13.4`** (64-bit) on Windows 11 (`10.0.26300-SP0`).
- **Exact pinned dependencies:** [`requirements-mission12.txt`](../requirements-mission12.txt) (`numpy==2.5.4`, `pandas==2.3.0`, `scipy==1.16.0`, `scikit-learn==1.7.0`, `matplotlib==3.11.2`, `streamlit==1.45.1`, `plotly==6.2.0`, `pytest==9.2.0`).
- **External MILP solver:** None needed (`scipy.optimize.milp` bundles HiGHS).

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements-mission12.txt
# Extract the supplied ZIP into data\ghost\raw\ (never commit data\ghost\)
Expand-Archive -Path "<path>\PS2_THE_GHOST_POPULATION_Datasets_Final.zip" -DestinationPath "data\ghost\raw" -Force
```

---

## 5. Stage 1–7 Execution Sequence & Expected Runtime

All commands run from the repository root with **zero internet access** and fixed seed **`SEED = 42`**:

```powershell
.\.venv\Scripts\python.exe scripts\run_ghost_stage1.py             # ~1.2 s
.\.venv\Scripts\python.exe scripts\run_ghost_stage1_1_partition.py # ~0.02 s
.\.venv\Scripts\python.exe scripts\run_ghost_stage2_baselines.py   # ~0.7 s
.\.venv\Scripts\python.exe scripts\run_ghost_stage3_observation.py # ~6.8 s
.\.venv\Scripts\python.exe scripts\run_ghost_stage4_occupancy.py   # ~7.5 s
.\.venv\Scripts\python.exe scripts\run_ghost_stage5_ledger.py      # ~5.0 min (298.81 s, B=200 bootstrap)
.\.venv\Scripts\python.exe scripts\run_ghost_stage6_monitoring.py  # ~3.4 s
.\.venv\Scripts\python.exe scripts\run_ghost_stage7_expedition.py  # ~9.6 s
.\.venv\Scripts\python.exe -m pytest -q                            # ~15–25 s (103 tests)
```

*Total runtime:* `~29 s` excluding Stage 5.2; `~5.5 min` (`~328 s`) including full `B=200` Stage 5.2 bootstrap refits.  
*Reproducibility note:* Clean-room execution on Windows 11 / Python 3.13.4 reproduces **exact SHA-256 bit-for-bit matches for ALL `32 / 32` Mission 12 CSVs** (Stages `1`, `1.1`, `2`, `3`, `4`, `5.2` [`B=200`], `6`, and `7`). Minor `1e-12`–`1e-15` differences may occur across different OS/BLAS/HiGHS versions.

---

## 6. Stage 8 Dashboard Startup & Offline Execution

No internet, API keys, or cloud services are required (zero external URLs; Plotly JS ships bundled):

```powershell
# Offline data-load integrity check (no web server):
.\.venv\Scripts\python.exe scripts\run_ghost_dashboard.py --check

# Launch offline dashboard:
.\.venv\Scripts\streamlit.exe run scripts\run_ghost_dashboard.py --browser.gatherUsageStats false
```

---

## 7. `CAL` / `BLIND` Separation

- `site_partition_manifest.csv` assigns `60` sites to **`CAL`** (`20` per region; rows present in `reference_occupancy.csv`) and `60` sites to **`BLIND`** (`20` per region; absent from `reference_occupancy.csv`).
- Every script asserts `len(set(ref["site_id"]) & blind_sites) == 0`.
- `ghost_dashboard.py` enforces `_read_safe_csv()`, raising `ValueError` if any loaded table contains `occupied`.
- In Stage 7, **`BLIND` (`20` sites, `30` units, `C/N/S = 5/8/7`)** is the **operational expedition candidate** and **`CAL` (`18` sites, `30` units, `C/N/S = 4/10/4`)** is the development/validation comparison — **never** combined into a `60`-unit expedition.

---

## 8. Scientific Assumptions & Known Limitations

- **Synthetic detector outputs:** All detector rows are tagged `is_synthetic = True`.
- **Observational confounding:** `F2` firmware appears exclusively at `night` in `CENTRAL`/`NORTH` and accounts for `100%` of `SOUTH W2–W3` (`0` contemporaneous `F1` overlap). Do **not** claim causal firmware effects.
- **Frozen occupancy in Stage 6:** Monitoring-condition sensitivity (`A`–`D`) holds Stage 4 occupancy posteriors frozen (`posterior_recomputed = False`). Scenario `B` in `SOUTH W2–W3` is flagged `extrapolated_no_f1_overlap_in_wave` and reported as `N/A (extrapolated)`. Scenario `C` adjusts continuous `effort_ratio` on already-valid visits only.
- **Uncertainty disclosures (Stage 5.2 / 9.1):**
  - `CAL` observation-model quantities (`miss_risk`, `false_report_risk`, `monitoring_information`, sensitivity curves) use **full-`CAL` fitted models** (in-sample for `CAL`, out-of-sample for `BLIND`).
  - `CAL` bootstrap sites average **`~74` OOB draws** (`53–93` of `B=200`); `BLIND` uses all **`200` draws**.
  - `state_uncertainty`, `parameter_uncertainty`, and `model_sensitivity` are strongly correlated (`CAL` Spearman `ρ = 0.86–0.98`).
  - `monitoring_information` is a *realised* `log_likelihood_evidence_contrast` (inflated by false positives; NOT expected information gain). Prefer **Stage 6 exact `SSI`/`MIG`** for monitoring-design informativeness.
  - Status thresholds (`0.35 / 0.65`) are calibrated on `CAL_OOF` (not doubly nested); `ghost_report_suspect` retains **`~9.5%` actual presence** on `CAL`.
- **Stage 7 field assumptions:** `p_det`, `p_fp`, and `n_visits` are **assumed** (`is_assumption = True`); `sites.csv::audit_cost` (`1..5`) represents abstract resource units assuming a concurrent multi-species visit (no species-specific costs supplied); `robust_candidate` reflects cost-to-information efficiency, not ecological importance. Current-day visits cannot directly verify `W0–W2` occupancy or confirm historical extinction.
- **Residual overdispersion:** Covariate-adjusted Pearson dispersion on `CAL` is near `1.0` (`TP_cell = 1.066`, `FP_cell = 0.951`, `TP_survey = 0.988`, `FP_survey = 0.974`).
- **Stage 1 conservative score filter:** `640` valid-effort rows with missing `model_score` and valid binary `reported_detection` are excluded (`det rate = 0.1469` vs `0.1563` for valid-score rows).

---

## 9. Claim Classifications

- **Demonstrated** *(on supplied `CAL` benchmark)*: Exact 4-wave HMM eliminates `SOUTH` naive phantom surge (`Brier 0.0640`, `AUC 0.9729`); `model_score` cannot separate TP from FP (`0.7550` vs `0.7525`); `NORTH` SSI degrades `0.325 → 0.712`; HiGHS MILP achieves `mip_gap = 0.0` (`+115–117%` vs random mean under identical `30`-unit constraints); near-1.0 covariate-adjusted Pearson dispersion.
- **Model-Dependent**: `BLIND` occupancy trajectories, `ecological_status` counts, `B=200` parameter SDs, Scenario `A`–`D` sensitivity shifts, local extinction probabilities.
- **Assumption-Dependent**: Stage 7 EIG values and `robust_candidate` tags (depend on assumed `p_det`/`p_fp`/`V` and abstract shared-visit `audit_cost`); exact SSI conditional independence.
- **Unverified / Further Validation Required**: True `BLIND` occupancy accuracy (withheld); empirical field-team accuracy & per-species costs; `SOUTH W2–W3` `F1` counterfactuals; real-world non-synthetic field deployments; doubly nested threshold calibration.

---

## 10. Troubleshooting

- **Matplotlib font-cache warning in restricted sandboxes:** Benign (`Permission denied: fontlist-*.json`). Set `$env:MPLCONFIGDIR` to a writable directory to silence it.
- **Streamlit `credentials.toml` permission error in restricted environments:** Set `$env:USERPROFILE` to a writable scratch directory before running `streamlit run`.
- **Stage 5.2 runtime:** Expect `~5 min` (`~300 s`) on CPU; do not interrupt mid-run.
- **Dashboard shows empty `BLIND` chart on older commits:** Fixed in Stage 9.1 (`d5b1a5e` — `BLIND_ESTIMATE_ONLY`).
