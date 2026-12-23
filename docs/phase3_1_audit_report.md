# ARANYA — Phase 3.1: Scientific Acceptance & Integration Audit

**Branch:** `m2/p2-species-banks`  
**Base commit (Phase 3):** `1ce71f5702ea1feca674b256c90b10b7fe5dc69a`  
**Scope:** Resolves the three Phase 3.1 audit issues without modifying protected baseline outputs (`outputs/{audio,images,falsification,adaption}/`, `data/`, `backups/`), without tuning thresholds on test data, without Adaption API calls (`0` credits), and without starting Phase 4.

---

## 1. Issue 1 — Corrected `no_animal_detection` Verdict Semantics

- **Problem identified:** Phase 3 mapped `253` CCT20 `no_animal_detection` observations to `noise_or_artefact`. A missing detector output above `conf=0.20` does **not** prove environmental noise or artefact (e.g., occluded, distant, or night-IR animals).
- **Fix in `src/falsification_engine/open_set_v2.py`:**
  - Added an explicit `technical_status` field on `LabelFreeObservationInput` and `OpenSetVerdict` (keeping the canonical **4 biological verdicts** unchanged).
  - `detector_no_detection`, `empty_unconfirmed`, `obstructed_animal`, `low_quality_image`, and `missing_embedding` now return **`ambiguous_insufficient_evidence`** (never `noise_or_artefact`).
  - Only `confirmed_non_wildlife_trigger` (`person`/`vehicle`), `corrupt_signal`, and `confirmed_artefact` return **`noise_or_artefact`**.
- **Updated Phase 3.1 full-manifest result (`open_set_phase3.json`):**
  - All **`253 / 253`** CCT20 `no_animal_detection` rows → **`technical_status = "detector_no_detection"`**, **`primary_verdict = "ambiguous_insufficient_evidence"`** (`0` misclassified as `noise_or_artefact`).
- **Tests added (`tests/test_phase3_1_audit.py`):** Explicitly verify empty images, detector misses, obstructed animals, low-quality images, and genuine environmental/non-wildlife artefacts.

---

## 2. Issue 2 — Application & Dashboard Integration (Leave-Self-Out Verified)

- **Gap found:** `src/dashboard/app.py` and the pipeline did not yet surface the Phase 3 v2 reference banks or label-free open-set scores.
- **Fix (non-destructive; v1 `outputs/falsification/` untouched):**
  - Created `src/falsification_engine/open_set_integration.py` scoring all `48` baseline observations (`20` audio + `28` image) label-free against `outputs/v2/banks/{audio,image}_species_bank.npz` using frozen Phase 3 calibration thresholds (`outputs/v2/open_set/calibration_thresholds.json`).
  - Enforces strict model/revision/dimension validation:
    - Audio: `BirdNET-v2.4-fp16-litert-fallback`, `1024`-dim, **`is_perch=False`** (`25` WG species, `150` bank rows).
    - Image: `imageomics/bioclip-2@2957b322090f9cb17ae72c71981c7218a28d81e0`, `768`-dim (`10` US CCT20 classes, `591` bank rows — **NOT Western Ghats**).
  - Enforces strict **leave-self-out exclusion** (`score_single_leave_self_out`) so no reference observation can match itself via NN or class prototype:
    - Audio overlap excluded: **`1` observation** (`AUD:birdclef2024:cohcuc1:XC382501`).
    - Image overlap excluded: **`7` parent frames** (`599fbdfa`, `5968c18b`, `599d7b2a`, `5a116c2c`, `59452b3b`, `599a59dc`, `58f293e9`).
  - Dataset labels are **never** passed into scoring or verdict logic (`dataset_labels_used_in_verdicts: false`); they are retained only in `eval_only_dataset_label` for audit.
  - Wrote `outputs/v2/open_set/baseline_48_open_set_verdicts.csv` and `outputs/v2/open_set/integration_status.json`:
    - `verdict_counts`: `known_species: 17`, `noise_or_artefact: 5`, `ambiguous_insufficient_evidence: 26`, `candidate_biological_pattern: 0`
    - `technical_status_counts`: `ok: 40`, `confirmed_non_wildlife_trigger: 5`, `detector_no_detection: 3`
  - Wired read-only display into `src/dashboard/app.py` Section 1 (live integration banner) and Section 9 (`Phase 3.1 Label-Free Open-Set Engine (v2 Reference Banks)` showing bank configs, self-match exclusions, and all 48 live label-free scores/statuses). Verified via Streamlit `AppTest`.

---

## 3. Issue 3 — Image Open-Set False-Rejection Investigation (`val` + `bank` ONLY)

Zero test or held-out data was inspected to explain or alter thresholds.

### Calibration Table (`val_known` `n=202` vs `bank_LOSO` `n=591`)

| Score | `val_known` mean (med) | `bank_LOSO` mean (med) | Calib AUROC | Youden Thr | Calib TPR | Calib FPR | Youden J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top1_proto_sim` | `0.9052` (`0.9041`) | `0.8766` (`0.8796`) | `0.6983` | `0.9179` | `0.9103` | `0.5792` | `0.3311` |
| **`nn_sim`** *(selected)* | `0.9298` (`0.9339`) | `0.8956` (`0.9026`) | **`0.7245`** | **`0.9216`** | `0.6988` | **`0.3515`** | `0.3473` |
| `proto_margin` | `0.0368` (`0.0329`) | `0.0184` (`0.0106`) | `0.7136` | `0.0284` | `0.8156` | `0.4505` | `0.3651` |
| `top1_zscore` | `0.1054` (`0.3076`) | `-0.4017` (`-0.3583`) | `0.6696` | `-0.1733` | `0.5854` | `0.2921` | `0.2934` |

### Root Causes Found Strictly Inside `bank` + `val`

1. **Youden's J chose an aggressive high-FPR operating point on calibration itself:** `nn_sim >= 0.9216` already had **`calib_FPR = 35.15%`** on `val_known`, closely matching the **`37.17%`** test FPR — this was **not** test drift, it was Youden's equal weighting of TPR and FPR on overlapping BioCLIP 2 cosine distributions.
2. **Same-location inflation inside `bank_LOSO`:** Inside the bank, `same_class, SAME_location` cosine similarity averaged **`0.8369`** (`p90=0.9565`) vs `same_class, DIFF_location` **`0.8158`** (`p90=0.9312`) — **`+0.0211` higher**. Because `nn_sim` matches the single closest bank frame rather than averaging across locations, it appeared marginally strongest inside `bank_LOSO` calibration (`0.7245` vs `0.7136`) even though it generalizes worse across camera locations.
3. **Heterogeneous coarse-class variance (per-class `val_known` FPR at `nn_sim=0.9216`):**
   - High false rejection on broad/multi-species umbrella classes: **`bird` `66.7%`**, **`rodent` `57.9%`**, **`squirrel` `50.0%`**, `fox` `42.9%`, `rabbit` `42.9%`.
   - Low false rejection on visually tight classes: **`coyote` `14.3%`**, **`opossum` `15.0%`**, **`skunk` `17.4%`**.

### Scientific Integrity Decision

- **No threshold or score was changed using final test results.** `nn_sim @ 0.9216` remains the pre-selected calibration operating point; no AUROC improvement is claimed for image (`ΔAUROC = -0.0158`, 95% CI `[-0.0655, +0.0340]`).
- All 4 scores × 3 operating points — now explicitly including **`unknown_acceptance_rate` (`1 − TPR`)** and **`false_rejection_rate` (`FPR`)** — are reported in [`outputs/v2/eval/open_set_phase3_report.md`](../outputs/v2/eval/open_set_phase3_report.md) and [`outputs/v2/eval/open_set_phase3.json`](../outputs/v2/eval/open_set_phase3.json).

---

## 4. Remaining Limitations

1. **Zero held-out species in `val`** — Phase 4 should consider multi-fold class-level nested CV strictly on `bank` + `val` so class-balanced / fixed-FPR calibration (e.g., `val_FPR <= 0.15`) can be tested without touching held-out test sets.
2. **Pretrained encoder exposure** — All `5/5` held-out audio species are present in BirdNET v2.4's label list; `cat` and `raccoon` are likely exposed in BioCLIP 2 (`docs/encoder_exposure.md`).
3. **Independent datasets** — BirdCLEF 2024 WG audio and CCT20 US fauna remain strictly unlinked (`0` cross-modal links).
4. **Coarse image class labels** — `bird` and `rodent` aggregate multiple species, inflating within-class spread and false rejection under a single global threshold.
