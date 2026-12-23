# ARANYA — Phase 1: Baseline, Reproducibility & Safety Audit

**Branch:** `m2/p1-baseline`  
**Base commit (`main`):** `5eed662c518794ea29d8302e96c650a4e4a7dd62`  
**Audit date:** 2026-12-23  
**Scope:** Strictly read-only baseline freeze, verification, reproducibility audit, dependency audit, and dashboard audit. Zero scientific logic changes, zero modifications to Person 1/2/3/Falsification/Adaption outputs, zero Adaption API calls (`0` credits spent), no Ghost Population work, and no push/merge.

---

## 1. Git State & Privacy Scan

| Item | Result |
| --- | --- |
| Original branch & HEAD | `main` @ `5eed662c518794ea29d8302e96c650a4e4a7dd62` |
| Working branch | `m2/p1-baseline` (branched cleanly from `main`) |
| Tracked files | `110` |
| Personal absolute paths in tracked files | `0` hits |
| Exposed secrets / API keys in tracked files | `0` hits |
| Local gitignored media present | `25` raw CCT20 JPEGs, `20` crops, `20` BirdCLEF `.ogg` files, `MDV6-yolov9-c.pt` |
| Existing Person 1 backup untouched | `backups/person1_audio_completed/`: `22 OK, 0 BAD` |

---

## 2. Baseline Freeze (`backups/baseline_v1/`)

A separate frozen snapshot was created at `backups/baseline_v1/` with `backups/baseline_v1/MANIFEST_SHA256.txt` and `outputs/v2/baseline/baseline_manifest.json` (leaving `backups/person1_audio_completed/` completely untouched).

- **Files frozen:** `87` files (`12,560,067` bytes)
- **SHA-256 verification:** `0` mismatches
- **Included:** `src/`, `tests/`, `scripts/`, `docs/`, `outputs/{audio,images,falsification,adaption}/`, `data/adaption/`, `data/audio/sample_metadata.csv`, `data/images/sample_image_metadata.csv`, `README.md`, `requirements.txt`, `.gitignore`, `.gitattributes`
- **Excluded:** `.env`, `.env.*`, credentials, `.venv/`, `models_cache/`, `__pycache__/`, `*.pyc`, raw media (`data/audio/sample_audio/`, `data/images/raw/`, `data/images/crops/`), full metadata dumps, and `backups/person1_audio_completed/`
- **Git hygiene choice:** `backups/baseline_v1/` is kept locally on disk as a frozen safety backup (NOT committed to Git) to avoid duplicating `~12.56 MB` of tracked source/data blobs and triggering pytest collection collisions in clean checkouts. The full SHA-256 manifest is committed at `outputs/v2/baseline/baseline_manifest.json`.

---

## 3. Verification & Test Suite Results

Full stdout/stderr and timings are recorded in [`outputs/v2/baseline/test_results.json`](../outputs/v2/baseline/test_results.json).

| Check | Command | Exit | Time | Result |
| --- | --- | ---: | ---: | --- |
| Full pytest (bare) | `.venv\Scripts\python.exe -m pytest -v` | `2` | `9.43 s` | **FAIL** — 3 `import file mismatch` collection errors caused by `backups/baseline_v1/tests/` colliding with `tests/` |
| Scoped pytest | `.venv\Scripts\python.exe -m pytest tests -v` | `0` | `2.90 s` | **PASS** — `19 passed in 2.90s` |
| Person 1 audio verifier | `.venv\Scripts\python.exe scripts/verify_audio_outputs.py` | `0` | `3.35 s` | **PASS** — `(20, 1024)` `float32`, all finite, L2 `[1.0, 1.0]`, 5-CSV alignment |
| Person 2 image verifier | `.venv\Scripts\python.exe scripts/verify_image_outputs.py` | `0` | `4.01 s` | **PASS** — `25/25` raw SHA-256 unchanged, `28` detections, `20` crops, `0` invented lat/lon |
| Person 3 BioCLIP verifier | `.venv\Scripts\python.exe scripts/verify_image_embeddings.py` | `0` | `2.06 s` | **PASS** — `(20, 768)` `float32`, all finite, L2 `[1.0, 1.0]`, `3/3` bobcat IDs preserved |
| Falsification Engine (non-destructive shadow run) | `run_falsification_pipeline(REPO, <temp_dir>)` | `1` | `0.21 s` | **PATH DIFF ONLY** — all 3 CSVs byte-for-byte identical; all 48 records, 288 tests, 48 verdicts, and 48 queue rows identical; only `npy_path` changed from relative to absolute because an absolute `project_root` was passed |
| MegaDetector dry-run determinism | `.venv\Scripts\python.exe scripts/run_megadetector.py --dry-output` | `0` | `83.0 s` | **PASS** — `28/28` rows matched `outputs/images/megadetector_detections.csv` identically (including `0.2001` on `58d61307`) |
| Streamlit `AppTest` (all 9 sections) | `AppTest.from_file('src/dashboard/app.py')` | `0` | `9.33 s` | **PASS** — `9/9` sections rendered with `0` exceptions (stale text flagged; see Section 6) |

---

## 4. Reproducibility Audit Findings

Detailed structured findings live in [`outputs/v2/baseline/reproducibility_audit.json`](../outputs/v2/baseline/reproducibility_audit.json).

### 4.1 Why Two of Three Verification Scripts Fail on a Fresh Clone

| Script | Local | Fresh Clone | Cause |
| --- | --- | --- | --- |
| `scripts/verify_audio_outputs.py` | PASS | **PASS** | Reads only tracked CSV/NPY files under `outputs/audio/`. Never opens `.ogg` files. |
| `scripts/verify_image_outputs.py` | PASS | **FAIL** | Hard-asserts gitignored `data/images/raw/*.jpg` existence/SHA-256 (lines 46–53) and gitignored `data/images/crops/*.jpg` existence/dimensions (lines 77–87). No metadata-only mode exists. |
| `scripts/verify_image_embeddings.py` | PASS | **FAIL** | Hard-asserts gitignored `data/images/crops/*.jpg` existence and PIL readability (lines 87–91). Does *not* require `open_clip_torch` or `timm` at verification time. |

### 4.2 Investigation of Reported 20-Image-Record Changes

- **Directly tested on this laptop:**
  - `select_and_download_cct20.py` selection logic against `data/images/caltech_images_20210113.json` (`SEED=42`) matched `data/images/sample_image_metadata.csv` **`25/25` in exact order**.
  - `run_megadetector.py --dry-output` reproduced `outputs/images/megadetector_detections.csv` **`28/28` rows identically**, including all `20` animal `CROP:` records and the borderline `0.2001` vehicle detection on `DET:cct20:58d61307-23d2-11e8-a6a3-ec086b02610b:det0`.
- **No 20-row drift was reproduced locally.** However, concrete cross-machine / fresh-clone risks were identified:
  1. **Cross-CPU floating-point delta:** `outputs/images/image_embedding_smoke_test.md` recorded a `0.0001` CPU FP rounding difference (`0.2001` vs `0.2002`) on `58d61307` (`car`), sitting right on `DEFAULT_CONF_THRESHOLD = 0.20`.
  2. **Unpinned weights & runtime:** `download_megadetector_weights.py` checks only file size (`> 10 MB`), not SHA-256. `run_megadetector.py` does not pin torch seeds/threads or exact `ultralytics`/`opencv` versions.
  3. **Fresh-clone behavior:** Running `run_megadetector.py` without `data/images/raw/` turns all `25` images into `processing_status="error"`.
  4. **JPEG byte drift:** Re-encoding crops with `Pillow quality=95` can differ byte-for-byte across `libjpeg` builds.
  5. **Commit `a9c7004` note:** Integrating Person 3's `20` BioCLIP 2 embeddings changed `outputs/falsification/{verdicts.csv,falsification_results.csv,investigation_queue.csv}` across those `20` image rows — expected integration update, distinct from MegaDetector nondeterminism.

### 4.3 Proposed Recovery Mechanism (For Phase 2)

1. Add `--metadata-only` and `--require-media` CLI flags to `verify_image_outputs.py` and `verify_image_embeddings.py`.
2. Add a checksum-verified media restore script for the `25` CCT20 JPEGs (verified against `original_sha256`) and `MDV6-yolov9-c.pt` (pinned SHA-256). Keep BirdCLEF downloads gated behind user Kaggle auth.
3. Add a `pytest.ini` / `pyproject.toml` with `testpaths = tests` and `norecursedirs = backups .venv models_cache`.
4. Normalize `npy_path` in `EvidenceCollector` relative to `project_root`.
5. Adopt a tolerance-aware comparison mode (e.g., `1e-3` on conf/bbox) for cross-CPU MegaDetector checks.

---

## 5. Dependency Audit

Full AST import audit is saved in [`outputs/v2/baseline/dependency_audit.json`](../outputs/v2/baseline/dependency_audit.json), with a separate reviewable pin snapshot at [`requirements-pinned-proposed.txt`](../requirements-pinned-proposed.txt) (`requirements.txt` untouched).

- **Python:** `3.13.4` (`.venv` created with `include-system-site-packages = true`)
- **Third-party top-level imports found across `src/`, `scripts/`, `tests/`:** `13`
- **Imported packages missing from `requirements.txt` (`4`):**
  - `streamlit` (`1.45.1`, global site-packages) — required by `src/dashboard/app.py`
  - `plotly` (`6.2.0`, global site-packages) — required by `src/dashboard/app.py`
  - `adaption` (`0.21.0`, `.venv`) — used by `scripts/adaption_*.py`
  - `open_clip_torch` (**NOT INSTALLED locally**) — top-level import in `scripts/run_bioclip2.py` (installed on Person 3's laptop as `4.3.0`, with `timm 1.0.32` and `safetensors 0.8.0` vs local `0.5.3`)
- **Test tool missing from `requirements.txt`:** `pytest` (`9.2.0`)
- **Site-package leakage risk:** `11/18` packages declared in `requirements.txt` (`pandas`, `numpy`, `scipy`, `scikit-learn`, `soundfile`, `pillow`, `opencv-python`, `torch`, `requests`, `tqdm`, `kaggle`) plus `streamlit` and `plotly` resolve from global system site-packages rather than `.venv`.
- **Known conflict warnings:** Installing full `megadetector` tries to downgrade `protobuf` and reinstall `torch 2.16` (`~132 MB`); full `PytorchWildlife` pulls `gradio`/`torchaudio` and emits a deprecation `FutureWarning` pointing to `sparrow-engine`.

---

## 6. Dashboard Audit (`src/dashboard/app.py`, Read-Only)

All **9 sections** rendered via Streamlit `AppTest` with **`0` exceptions** and dynamic sidebar status correctly showing `BioCLIP 2: Connected` (`0` cross-modal links).

| Issue Type | Location | Finding |
| --- | --- | --- |
| **Stale BioCLIP banner (Active Bug)** | Section 1 (`render_overview`, `col_c`, line ~257–262) | Unconditionally renders `st.error`: `"All 20 animal crops await Person 3's BioCLIP 2 embeddings (not_available)..."` even when `bioclip_status.available == True`. |
| **Stale subtitle** | Section 1 metric card 5 (line ~219) | Hard-codes `"Needs review or BioCLIP 2"`. |
| **Hard-coded prose instead of dynamic data** | Section 1 (`col_a`, `col_b`, `col_c`), Section 2 (`"threshold (0.05)"`), Section 3 (`"(28 rows)"`), Section 4 HDBSCAN caption (`"Across all 4 tested ... 2 clusters ({0: 3, 1: 6}) and 11 outliers (0.55)"`), Section 9 Audio Embeddings card (`"BirdNET v2.4"`) | Should be computed from loaded CSV/JSON frames in Phase 2. |
| **Side-effect warning** | `load_dashboard_data()` & sidebar button | Auto-writes `outputs/falsification/` if `evidence_records.json` is missing; `"Refresh Engine Outputs"` button overwrites `outputs/falsification/` directly. |
| **Note on Section 8 `"pending"` hit** | Section 8 (`Verdict Explorer`) | `AppTest` matched `"pending"` inside real generated evidence/next-action strings (e.g., pending taxonomic review), not the stale BioCLIP banner. |

---

## 7. Scientific Baseline Snapshot (Frozen Values)

| Metric | Baseline Value |
| --- | --- |
| Total observations | **`48`** (`20` audio + `28` image) |
| Cross-modal links | **`0`** (independent datasets) |
| Falsification test records | **`288`** (`6` tests × `48` observations) |
| Test status totals | `passed: 85`, `inconclusive: 131`, `not_available: 64`, `failed: 8` |
| Verdict counts | `known_species: 17` (all audio), `noise_or_artefact: 5` (all image), `ambiguous_insufficient_evidence: 26` (`3` audio, `23` image), `candidate_biological_pattern: 0` |
| Validation issues | **`0`** |
| Audio embeddings | BirdNET v2.4 `(20, 1024)` `float32`, L2-normalized, `is_perch=False` |
| Audio HDBSCAN (all 4 param pairs) | `2` clusters `{0: 3, 1: 6}` + `11` outliers (`0.55`) |
| Audio flagged (`!= known_species`) | `lesyel1/XC366014.ogg` (no detection), `bkskit1/XC762276.ogg` (`Water Rail`, `0.7100`), `ruftre2/XC577951.ogg` (`Yellow-billed Babbler`, `0.6798`) |
| Image detections (MegaDetector V6) | `28` rows from `25` images: `animal: 20` (`20` crops), `vehicle: 3`, `person: 2`, `empty (no_detection): 3` |
| BioCLIP 2 embeddings | `imageomics/bioclip-2 @ 2957b322090f9cb17ae72c71981c7218a28d81e0`, `(20, 768)` `float32`, L2 `[1.0, 1.0]`, off-diag sim `[0.5666, 0.7286, 0.9619]` |
| Investigation queue | `48` rows — `high: 7`, `medium: 19`, `low: 22` |

### Falsification Test Matrix (288 Records)

| Test | `passed` | `inconclusive` | `not_available` | `failed` |
| --- | ---: | ---: | ---: | ---: |
| `cluster_stability` | 9 | 11 | 28 | 0 |
| `ecological_plausibility` | 0 | 48 | 0 | 0 |
| `known_species` | 17 | 23 | 8 | 0 |
| `noise_and_artefact` | 29 | 14 | 0 | 5 |
| `repeatability` | 0 | 20 | 28 | 0 |
| `signal_quality` | 30 | 15 | 0 | 3 |

### Adaption AI Baseline Records (No API Calls Made in Phase 1)

| Experiment / Asset | ID / File | Status & Key Baseline Facts |
| --- | --- | --- |
| Credit balance | Account ledger | `1,000.0` initial → `121.0` spent/reserved → **`879.0` remaining** (`0` spent in Phase 1) |
| Invent (1,200 synthetic) | `805433fb-816e-4aea-b25c-998e735b7da2` | `120.0` cr, `1,200` rows, `0` dups, `1,198/1,200` JSON-parseable, skewed (`noise: 757`, `ambiguous: 391`, `known: 31`, `candidate: 20`, `invalid: 1`), `passed_hard_gates: true` |
| Adapt (34 real train rows) | Seed `fb2b2ccc-926f-4239-a1a9-61b1cea75881` → output `4ea5412a-4596-47ef-a7bd-9197c8118b67` | `1.0` cr, headline **`-1.0%`** (`10.0 → 9.9`), `raw_results` **`+3.99%` overall** (`9.5 → 9.9`) / **`+8.7%` completion** (`9.09 → 9.88`) / **`-0.3%` message** (`9.94 → 9.91`); `34/34` original prompts & completions preserved; **`6/34` verdict drifts** caught in `enhanced_completion` |
| Local synthetic fallback | `data/adaption/aranya_synthetic_fallback_1200.jsonl` | `0` cr, `1,200` rows (`10×120`), `0` issues, `is_synthetic=true`, never uploaded or trained on |

---

## 8. Acceptance Criteria Checklist

1. Git state documented (`main` @ `5eed662`, working on `m2/p1-baseline`) — **Done**
2. Baseline files have SHA-256 checksums (`backups/baseline_v1/MANIFEST_SHA256.txt` + `outputs/v2/baseline/baseline_manifest.json`) — **Done**
3. Existing tests executed and recorded (`outputs/v2/baseline/test_results.json`) — **Done**
4. Existing pipeline verification results documented — **Done**
5. Fresh-clone failures have specific code-level explanations — **Done**
6. Dependency gaps documented (`outputs/v2/baseline/dependency_audit.json` + `requirements-pinned-proposed.txt`) — **Done**
7. Dashboard sections checked (9/9 rendered; stale BioCLIP error card & hard-coded labels flagged) — **Done**
8. Existing scientific outputs remain unchanged — **Verified**
9. No paid Adaption operations occurred (`0` credits spent) — **Verified**
10. No credentials or personal absolute paths exposed — **Verified (`0` hits across `110` tracked files)**

---

**Stopped after Phase 1 audit.**

---

## 9. Phase 1.1 — Baseline Stabilisation

Applied on branch `m2/p1-baseline` (on top of `23bdc30`) with zero changes to scientific verdict logic, Person 1/2/3 original outputs, frozen `outputs/falsification/`, Adaption datasets/records, or `requirements.txt` (`0` Adaption API calls / credits spent).

### Fixes Implemented

1. **Pytest collection (`pytest.ini`):** Added `testpaths = tests` and `norecursedirs = backups .venv models_cache .pytest_cache __pycache__`. Bare `pytest` no longer collides with `backups/baseline_v1/tests/` and runs all `24` tests cleanly (`19` original + `5` new stabilisation tests).
2. **Image verification modes & restore helper:**
   - Added `--metadata-only` and `--require-media` (default) flags to `scripts/verify_image_outputs.py` and `scripts/verify_image_embeddings.py`.
   - `--metadata-only` passes on fresh clones without gitignored media binaries while preserving all CSV, schema, ID, bbox, no-invented-lat/lon, model-revision, L2-norm, and Person 1 backup checks.
   - `--require-media` never silently skips missing files; it lists every missing/mismatched file and exits `1`.
   - Added `scripts/restore_media_assets.py` using HTTPS URLs and `original_sha256` from `data/images/sample_image_metadata.csv` plus pinned MegaDetector V6 SHA-256 (`daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4`, `51,572,347` bytes). Refuses to overwrite mismatched files without `--force`; writes via `.part` temp file only after SHA-256 match.
3. **Dashboard correctness (`src/dashboard/app.py`):**
   - Removed the stale unconditional BioCLIP `st.error` card in Section 1 (`col_c`); card now reflects `bioclip_status.available`, model name, and shape dynamically.
   - Replaced hard-coded values across Section 1 (metric card 5 subtitle and all 3 highlight cards), Section 2 (BirdNET threshold caption), Section 3 (row count in bar-chart title), Section 4 (HDBSCAN summary caption), and Section 9 (audio embedding model label) with file-derived values.
   - Preserved all 9 sections, layouts, and underlying scientific calculations.
4. **Relative path reproducibility (`src/falsification_engine/evidence_collector.py`):**
   - Added `_normalize_rel_path()` so `status["npy_path"]` is always normalized relative to `self.project_root`.
   - Shadow run with absolute `project_root` now matches frozen `outputs/falsification/` identically across all 5 files (ignoring `output_dir`).
5. **Dependency documentation (reviewed, `requirements.txt` unchanged):**
   - Reviewed [`requirements-pinned-proposed.txt`](../requirements-pinned-proposed.txt) without modifying `requirements.txt`.
   - Packages missing from `requirements.txt` and safe install commands (run inside `.venv` without heavyweight conflicting bundles like full `megadetector` or full `PytorchWildlife`):
     - Dashboard & tests: `pip install streamlit==1.45.1 plotly==6.2.0 pytest==9.2.0`
     - Optional Adaption scripts: `pip install adaption==0.21.0`
     - Optional Person 3 BioCLIP 2 (separate laptop / env): `pip install open_clip_torch==4.3.0 timm==1.0.32 safetensors==0.8.0`
     - Keep `--no-deps` for `torchvision==0.22.1`, `ultralytics`, and optional `PytorchWildlife==1.3.1` to prevent `protobuf` downgrades and redundant `torch` reinstalls.
6. **New tests (`tests/test_baseline_stabilisation.py`):** `5` automated tests covering relative `npy_path` normalization, `--metadata-only` vs `--require-media` for both image verifiers, `restore_media_assets.py` hash/refusal checks, and 9-section dashboard `AppTest` with zero stale BioCLIP text.

### Phase 1.1 Verification Results (`9/9` Passed)

| Check | Command | Exit | Time | Result |
| --- | --- | ---: | ---: | --- |
| Bare `pytest` | `.venv\Scripts\python.exe -m pytest -v` | `0` | `8.53 s` | **PASS** — `24 passed` |
| Person 1 audio verifier | `.venv\Scripts\python.exe scripts/verify_audio_outputs.py` | `0` | `1.36 s` | **PASS** |
| Person 2 metadata-only | `.venv\Scripts\python.exe scripts/verify_image_outputs.py --metadata-only` | `0` | `1.13 s` | **PASS** |
| Person 2 full-media | `.venv\Scripts\python.exe scripts/verify_image_outputs.py --require-media` | `0` | `1.34 s` | **PASS** |
| Person 3 metadata-only | `.venv\Scripts\python.exe scripts/verify_image_embeddings.py --metadata-only` | `0` | `1.09 s` | **PASS** |
| Person 3 full-media | `.venv\Scripts\python.exe scripts/verify_image_embeddings.py --require-media` | `0` | `1.34 s` | **PASS** |
| Media restore check | `.venv\Scripts\python.exe scripts/restore_media_assets.py --verify-only --include-weights` | `0` | `1.62 s` | **PASS** (`25` images + weights SHA-256 OK) |
| Falsification shadow run (abs root) | `run_falsification_pipeline(REPO.resolve(), <temp_dir>)` | `0` | `1.16 s` | **PASS** — identical across all 5 files |
| Streamlit `AppTest` (9 sections) | `AppTest.from_file('src/dashboard/app.py')` | `0` | `3.77 s` | **PASS** — `0` exceptions, `0` stale hits |
| Backup manifest `person1_audio_completed` | SHA-256 check | — | — | **`22` OK, `0` BAD** |
| Backup manifest `baseline_v1` | SHA-256 check | — | — | **`87` OK, `0` BAD** |

### Remaining Fresh-Clone Limitations

- BirdCLEF 2024 `.ogg` recordings (`data/audio/sample_audio/`) still require authenticated Kaggle CLI and competition-rule acceptance.
- Animal crops (`data/images/crops/`) are regenerated locally with `scripts/run_megadetector.py` after restoring raw CCT20 images and `MDV6-yolov9-c.pt`; a `0.0001` CPU FP delta (`0.2001` vs `0.2002`) was previously documented on borderline vehicle detection `58d61307`.
- `open_clip_torch`, `timm`, and BioCLIP 2 weights (`1.71 GB`) are not installed on this laptop; Person 3 verification validates precomputed `outputs/images/bioclip_embeddings.npy`.
- `requirements.txt` remains intentionally unchanged until Phase 2 dependency consolidation.

**Stopped after Phase 1.1 stabilisation.** Awaiting explicit approval before starting Phase 2.
