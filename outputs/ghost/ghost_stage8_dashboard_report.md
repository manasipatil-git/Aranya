# ARANYA — Mission 12 — Stage 8 Integrated Offline Ecological Intelligence Platform Report

**Branch:** `m12/ghost-intelligence`  
**Approved baselines:** Stage 6 (`401f5d1efe78b54ca6027eb7c548ae1573ceb23d`), Stage 7 (`0d34f21cd5203388d7a396796f8c2618de589e86`)  
**UI framework:** Existing project stack (**Streamlit + Plotly**, zero new framework added)  
**Offline-first:** **`True`** (zero external URLs, zero CDNs, zero API keys, zero cloud calls)  
**BLIND occupancy labels accessed:** **`False`** (`occupied` column strictly forbidden in every loaded frame)  
**Mission 02 & Stages 1–7 modified:** **`False`** (`git diff --stat` empty)  
**Committed / pushed / merged:** **`False`** (awaiting review & approval)

---

## 1. Platform Architecture

```text
outputs/ghost/*.csv (Stages 1–7 frozen pre-computed outputs, ZERO refitting)
        │
        ▼
src/ghost/ghost_dashboard.py
  ├── _read_safe_csv()              → rejects missing files or forbidden `occupied` column
  ├── load_ghost_platform_data()    → loads 14 CSVs, asserts 60 CAL / 60 BLIND disjointness
  ├── _cached_load()                → @st.cache_data for instant offline switching
  └── 6 Scientific Views (Forest Green / Sage / Warm Off-White / Restrained Amber):
        ├── A. Executive Dashboard          (KPIs + CAL vs BLIND side-by-side summary)
        ├── B. Ecological Truth Engine      (HMM trends + 95% CI vs naive + local extinction)
        ├── C. Ghost Ledger                 (4,800 records, B=200 SD, plain-English explanations)
        ├── D. Sensor Shadow Index          (4,800 exact 2^K cells, miss vs FP risk, MIG)
        ├── E. Monitoring Sensitivity       (A–D non-causal, frozen occ, SOUTH W2–W3 alert)
        └── F. Ghost Expedition Planner     (Operational BLIND 30u vs separate CAL 30u)
        │
        ▼
scripts/run_ghost_dashboard.py      → CLI `--check` or `streamlit run ... --browser.gatherUsageStats false`
```

### Offline Launch Commands
```powershell
# Verify data loading without starting a web server:
.\.venv\Scripts\python.exe scripts\run_ghost_dashboard.py --check

# Launch offline dashboard (no internet required):
.\.venv\Scripts\streamlit.exe run scripts\run_ghost_dashboard.py --browser.gatherUsageStats false
```

---

## 2. Key Design & Scientific Safeguards

- **Strict `CAL` / `BLIND` isolation:** Sidebar partition selector switches between `BLIND (Operational)` and `CAL (Validation)` — never silently mixes both. Executive Dashboard shows both side-by-side in clearly labelled cards.
- **No `BLIND` occupancy label access:** `_read_safe_csv()` raises `ValueError` if any loaded table contains `occupied`.
- **No bootstrap/model refitting:** Loads frozen Stage 4, 5.2 (`B=200`), 6, and 7 outputs directly for instant offline rendering.
- **Visible scientific disclosures across every relevant view:**
  - *Section B:* Occupancy ≠ abundance; low estimated presence ≠ confirmed extinction.
  - *Section C:* `monitoring_information` labelled `log_likelihood_evidence_contrast` (NOT KL divergence); `is_synthetic = True`.
  - *Section D:* Higher SSI = greater uncertainty caused by monitoring-design limitations (`4,800/4,800` exact `2^K` enumeration).
  - *Section E:* Non-causal warning; `posterior_recomputed = False` (frozen Stage 4 occupancy); Scenario `C` adjusts continuous `effort_ratio` on already-valid visits only; rust-tinted warning box explicitly flags `SOUTH W2–W3` Scenario `B` (`extrapolated_no_f1_overlap_in_wave`, excluded as `N/A (extrapolated)`).
  - *Section F:* `BLIND` (`20` sites, `30/30` units, `CENTRAL: 5, NORTH: 8, SOUTH: 7`) designated **operational expedition candidate**; `CAL` (`18` sites, `30/30` units) kept separate as development/validation comparison (**never** combined into `60` units); `audit_cost` (`1–5`) documented as abstract shared-visit units; field accuracy (`p_det=0.85, p_fp=0.02, V=3`) marked **assumed**; `robust_candidate` defined as efficiency/stability, not ecological importance.
- **Interactive Glossary:** All 8 required definitions (`Occupancy`, `Detection probability`, `False-report probability`, `Local extinction probability`, `Parameter uncertainty`, `Model sensitivity`, `Sensor Shadow Index`, `Expected information gain`) accessible in the sidebar.
- **Visual design:** Deep forest green (`#1F4E3D` / `#15362A`), muted sage (`#6B8E78`), slate teal (`#3D6E70`), warm off-white (`#F7F6F1`), restrained amber warnings (`#B86B1A`), muted rust extrapolation alerts (`#A24535`). Zero excessive gradients, animations, or clutter.

---

## 3. Five-Minute Scientific Jury Demonstration Script

**Minute 0:00–0:45 — Hook & Problem (`A. Executive Dashboard`):**
> *"ARANYA solves a fundamental ecology trap: **detection is not presence**. Across 120 sites, 10 species, 3 regions, and 4 waves, we keep 60 CAL validation sites strictly separated from 60 untouched BLIND sites. Every figure you see runs 100% offline — zero cloud calls, zero hidden-label access."*

**Minute 0:45–1:45 — Exposing the Phantom Surge (`B. Ecological Truth Engine` → `CAL`):**
> *"Watch `SOUTH` under naive detector counting (`any_report`): it jumps from `0.660` to `0.810` — looking like a booming wildlife recovery. Now look at the diamonds (CAL true occupancy) and ARANYA's solid line (our false-positive-aware dynamic HMM): occupancy actually stayed flat/declined (`0.540 → 0.525`). Our model completely eliminated the phantom surge."*

**Minute 1:45–2:30 — Explainable Evidence & Uncertainty (`C. Ghost Ledger` → filter `SOUTH`, `W3`, `ghost_report_suspect`):**
> *"Every single one of the 4,800 site-species-wave records carries plain-English explanations, `B=200` bootstrap parameter SDs, separate two-specification model sensitivity, miss risk, and false-report risk — never collapsing them into a fake single confidence score."*

**Minute 2:30–3:15 — Mapping Monitoring Blind Spots (`D. Sensor Shadow Index`):**
> *"The Sensor Shadow Index uses exact `2^K` entropy enumeration across all 4,800 records. `NORTH` degrades sharply (`0.325 → 0.712` CAL; `0.350 → 0.711` BLIND) as effort drops — showing exactly where silence reflects blind spots rather than absence. `SP04` is the hardest species to observe (`SSI = 0.648`)."*

**Minute 3:15–4:00 — Non-Causal Sensitivity & Honest Limits (`E. Monitoring Sensitivity`):**
> *"We explicitly refuse to claim causality or fabricate counterfactual posteriors. Scenarios A–D hold Stage 4 occupancy frozen to test model-implied detection sensitivity — and when Scenario B lacks contemporaneous `F1` overlap in `SOUTH W2–W3`, the platform flags it red as `extrapolated_no_f1_overlap_in_wave` rather than hiding it."*

**Minute 4:00–5:00 — Actionable 30-Unit Field Plan (`F. Ghost Expedition Planner` → `BLIND` tab):**
> *"Finally, exact HiGHS integer programming turns uncertainty into action under the official 30-unit budget and `>=2` sites per region. Our operational `BLIND` plan selects 20 sites (`C:5, N:8, S:7`) for **`76.04` bits** of direct current-presence information — **`+117.2%` more informative than random feasible sampling**, with `18/20` sites robust across 10 sensitivity scenarios. `CAL` stays separate as validation — never combined into 60 units."*

---

## 4. Verification Results

- **Offline loader check (`python scripts/run_ghost_dashboard.py --check`):**
  ```json
  {"offline_load_ok": true, "sites": 120, "cal_sites": 60, "blind_sites": 60, "ledger_records": 4800, "ssi_records": 4800, "blind_plan_sites": 20, "blind_plan_cost": 30.0, "occupied_col_present": false}
  ```
- **Full regression suite (`.\.venv\Scripts\python.exe -m pytest -q`):** **`101 passed in 25.31s`** (`82` Mission 02 + `19` Mission 12; `+3` new Stage 8 tests including full 6-section `AppTest`, filter test, zero-URL offline audit, and zero-`occupied` check).
- **Protected stages unchanged:** `git diff --stat` is empty (`0` modified tracked files — Mission 02 and Mission 12 Stages 1–7 untouched).
- **Live offline headless server probe:** `streamlit run scripts/run_ghost_dashboard.py --server.address 127.0.0.1 --server.port 8512 --server.headless true --browser.gatherUsageStats false` returned **`HEALTH= ok`**, **`STATUS= 200`** inside the no-network sandbox!

---

## 5. Working-Tree Files (Uncommitted)

**Modified tracked files:** `0`  
**New Stage 8 files (`4`):**
1. `src/ghost/ghost_dashboard.py`
2. `scripts/run_ghost_dashboard.py`
3. `tests/test_ghost_stage8_dashboard.py`
4. `outputs/ghost/ghost_stage8_dashboard_report.md`

*(Pre-existing untracked directories `backups/baseline_v1/` and `data/ghost/` remain untouched.)*
