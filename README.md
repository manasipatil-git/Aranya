# ARANYA — Wildlife Discovery & Conservation Intelligence

**OOTY HACKS 2026** · Submission branch: **`feat/aranya-product-ux`**

ARANYA helps researchers discover wildlife, evaluate evidence honestly, investigate unusual patterns, and prioritise conservation effort — running **offline on your computer** with zero cloud APIs.

> **Core scientific rule:** ARANYA never declares a confirmed new species. Every observation passes through conservative falsification checks (`known_species`, `candidate_biological_pattern`, `noise_or_artefact`, or `ambiguous_insufficient_evidence`).
>
> **Strict separation & disclosures:**
> - **Mission 02 — Beyond the Canopy** examines real **BirdCLEF 2024** (Western Ghats) audio and **CCT20** (California / US Southwest) camera-trap photos. These two datasets are **independent** — zero cross-modal links.
> - **BirdNET v2.4 FP16** (`is_perch=False`) produces acoustic candidates and 1024-d similarity scores (**not** calibrated probabilities).
> - **MegaDetector V6** (`MDV6-yolov9-c`) detects **animal / person / vehicle bounding boxes only** — it **never** identifies species.
> - **BioCLIP 2** (`imageomics/bioclip-2`) is deferred on low-RAM CPUs (`>= 4 GB` free RAM + `1.71 GB` weights, or Colab T4 GPU). Missing models are disclosed transparently, never simulated.
> - **Mission 12 — The Ghost Population** uses **synthetic monitoring data (`is_synthetic = true`)** — never real field observations. Occupancy ≠ abundance or confirmed extinction. Hidden `BLIND` ground-truth labels are never accessed.

---

## Quick Start for Evaluators (Windows PowerShell)

### Requirements
- **Python:** `3.11+` (tested on `3.13.4`)
- **Node.js:** `18+` (tested on `22.20.0`)
- **Git**

### 1. Clone this branch
```powershell
git clone --branch feat/aranya-product-ux https://github.com/manasipatil-git/Aranya.git
cd Aranya
```

### 2. Set up the Python virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(If you only want to run the Mission 12 dashboard/tests without ML inference, install `requirements-mission12.txt` instead.)*

### 3. Build the web interface
```powershell
cd frontend
npm ci
npm run build
cd ..
```

### 4. Launch ARANYA
**Recommended (Windows):** Double-click **`start_aranya.bat`** (or run `.\start_aranya.bat`).

**Cross-platform / CLI:**
```powershell
.\.venv\Scripts\python.exe scripts\run_evidence_lab.py --port 8000
```
Open **`http://127.0.0.1:8000/`**.

> Note: `scripts/run_evidence_lab.py` blocks duplicate servers on port `8000` (`ExclusiveHTTPServer`) and automatically hands off to `.venv\Scripts\python.exe` if invoked with system Python lacking `birdnet` / `ultralytics`.

---

## What Works Immediately vs. What Needs Additional Downloads

### Included in Git — works immediately after Step 3 (`npm run build`)
| Route | Feature | Data Included |
|---|---|---|
| `/` | Editorial homepage introducing both missions | Bundled local artwork (`frontend/public/art/*.jpg`) |
| `/mission02` | Mission 02 Phase 6 overview (`596` records, `0` links) | `frontend/public/data/mission02/*.json` |
| `/mission02/falsification` | Full ordered falsification verdict ledger & queue | `frontend/public/data/mission02/*.json` |
| `/big-picture` | Mission 12 trends & Phantom Surge (`CAL` example) | `frontend/public/data/{cal,blind}/trends.json` |
| `/missing` | Exact `2^K` Sensor Shadow Index & sensitivity charts | `frontend/public/data/{cal,blind}/ssi.json` |
| `/biodiversity` | Species cards (`SP01–SP10`) & lazy Ghost Ledger | `frontend/public/data/{cal,blind}/{species,ledger}.json` |
| `/investigate` | 30-unit expedition plan (`20` BLIND / `18` CAL, no fake GPS) | `frontend/public/data/{cal,blind}/expedition.json` |
| `/lab` | Evidence Lab shell & honest model-status cards | Included (live inference needs weights below) |

### Excluded from Git (size / licensing / competition rules) — optional downloads for live inference
| Asset | Local Path Expected | Size | How to Obtain |
|---|---|---|---|
| **BirdNET v2.4 FP16** weights | `models_cache/birdnet/acoustic-models/v2.4/tf/model-fp16.tflite` | `24.7 MB` | Auto-downloaded by `birdnet` package on first load (requires internet once) |
| **MegaDetector V6** weights | `models_cache/megadetector/MDV6-yolov9-c.pt` | `49.2 MB` | `.\.venv\Scripts\python.exe scripts\download_megadetector_weights.py` |
| **BioCLIP 2** weights *(optional / deferred)* | `models_cache/bioclip-2/open_clip_model.safetensors` | `1.71 GB` | Requires `>= 4 GB` free RAM or Colab T4 GPU — see [`docs/phase2_1_image_bank_setup.md`](docs/phase2_1_image_bank_setup.md) |
| **CCT20 sample photos** (`25` images) | `data/images/raw/` | `8.6 MB` | Download LILA JSON (`https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip`), extract `caltech_images_20210113.json` into `data/images/`, then run `.\.venv\Scripts\python.exe scripts\select_and_download_cct20.py` |
| **BirdCLEF 2024 audio** (`300` clips) | `data/v2/audio_files/` | `78.5 MB` | Accept Kaggle rules at `https://www.kaggle.com/competitions/birdclef-2024/rules` (credentials are never committed) |
| **Mission 12 raw CSVs** *(not needed to view dashboard)* | `data/ghost/` | `2.3 MB` | Restricted competition dataset — all safe precomputed JSON exports are already included in `frontend/public/data/` |

> **Graceful degradation:** If optional weights or raw sample media are missing on an evaluator's laptop, ARANYA **does not crash** — it honestly displays which models are unavailable, still accepts user-uploaded `WAV/FLAC/OGG/MP3` and `JPG/PNG` files whenever weights are installed, and keeps every precomputed Mission 02 and Mission 12 view fully usable.

---

## Feature & Route Map

| Route | Purpose | Data Mode |
|---|---|---|
| `/` | Plain-English homepage with 3 primary entry cards | Static |
| `/audio` | Bird recording check (5 curated samples + playback + upload + 5-question result) | **Live** (`BirdNET v2.4 FP16`) |
| `/photo` | Wildlife photo check (3 CCT20 previews + upload + 5-question result) | **Live** (`MegaDetector V6`, box detection only) |
| `/lab` | Full Evidence Lab including HDBSCAN batch discovery (`sklearn.cluster.HDBSCAN`) | **Live** (in-memory only) |
| `/mission02` | Mission 02 Phase 6 archive summary | Precomputed (real data) |
| `/mission02/falsification` | 596 ordered falsification verdicts & queue | Precomputed (real data) |
| `/big-picture` | Mission 12 regional trends & Phantom Surge | Precomputed (**synthetic**) |
| `/missing` | Exact `2^K` Sensor Shadow Index & Scenarios A–D | Precomputed (**synthetic**) |
| `/biodiversity` | Species observability & lazy-loaded Ghost Ledger | Precomputed (**synthetic**) |
| `/investigate` | 30-unit field-verification planner (no fabricated GPS) | Precomputed (**synthetic**) |
| `/evidence` | Hidden placeholder route for future methods summary | Placeholder (hidden from nav) |

---

## Verification Commands

```powershell
# Python regression suite (131 tests)
.\.venv\Scripts\python.exe -m pytest -q

# Frontend checks
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

## Key Documentation
- [`docs/evaluator/EVALUATOR_RUNBOOK.md`](docs/evaluator/EVALUATOR_RUNBOOK.md) — Complete evaluator guide (Windows/macOS/Linux, model checksums, dataset validation, Mission 02 & Mission 12 execution)
- [`docs/evaluator/HACKATHON_EVIDENCE_MATRIX.md`](docs/evaluator/HACKATHON_EVIDENCE_MATRIX.md) — Five-criteria Adaption AI evidence matrix (honest audit)
- [`docs/aranya_integration_schema.md`](docs/aranya_integration_schema.md) — Data contracts & separation rules
- [`docs/phase6_scientific_limitations.md`](docs/phase6_scientific_limitations.md) — Mission 02 limitations
- [`docs/mission12_reproducibility.md`](docs/mission12_reproducibility.md) — Mission 12 reproducibility & `CAL`/`BLIND` rules
- [`docs/phase2_1_image_bank_setup.md`](docs/phase2_1_image_bank_setup.md) — Colab GPU setup for BioCLIP 2

### Cross-Platform Startup & Setup Commands
```bash
# 1. Verify dependencies, RAM, disk, model checksums & datasets
.venv/bin/python scripts/verify_environment.py   # Windows: .venv\Scripts\python.exe

# 2. Download & verify BirdNET + MegaDetector weights (with optional real CPU smoke test)
.venv/bin/python scripts/setup_models.py --smoke-test

# 3. Validate any custom audio, image, or Mission 12 input folder
.venv/bin/python scripts/validate_dataset.py --modality mission12 --dir path/to/raw

# 4. Launch (Windows / macOS / Linux)
start_aranya.bat          # Windows
bash start_aranya.sh      # macOS / Linux
```

## Known Limitations
1. **BioCLIP 2** live photo species matching is deferred on low-RAM laptops (`>= 4 GB` free RAM required); MegaDetector V6 box detection runs locally and honestly reports the missing species encoder.
2. **`/evidence`** is an unfinished placeholder route kept hidden from navigation.
3. **Raw audio/photo media and model weights** are excluded from Git for size and licensing compliance (see table above); uploading your own `.wav`/`.ogg`/`.mp3`/`.flac` or `.jpg`/`.png` works as soon as BirdNET/MegaDetector weights are installed.
4. **Mission 12** (`The Ghost Population`) uses synthetic monitoring data (`is_synthetic = true`) and keeps `CAL` and `BLIND` strictly isolated.
