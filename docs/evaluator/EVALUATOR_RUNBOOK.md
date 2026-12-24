# ARANYA — Evaluator Runbook (Installation, Models, Datasets & Execution)

## 1. Fresh Installation (Windows / macOS / Linux)

**Prerequisites:** Python `3.11+` (tested `3.13.4`), Node.js `18+` (tested `22.20.0`), Git.

```bash
git clone --branch fix/evaluator-readiness https://github.com/manasipatil-git/Aranya.git
cd Aranya

# Python virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS / Linux:
# .venv/bin/python -m pip install -r requirements.txt

# Frontend build
cd frontend && npm ci && npm run build && cd ..
```

### Verify Environment
```bash
.venv\Scripts\python.exe scripts/verify_environment.py
```

### One-Click Launch
- **Windows:** `start_aranya.bat`
- **macOS / Linux:** `bash start_aranya.sh`
- **CLI (any OS):** `.venv\Scripts\python.exe scripts/run_evidence_lab.py --port 8000`

Open **`http://127.0.0.1:8000/`**. *(Note: `ExclusiveHTTPServer` prevents duplicate servers from stacking on port `8000` on Windows.)*

---

## 2. Automated Model Setup & Checksums

Run once online (or `--check-only` offline, `--smoke-test` for real CPU inference):
```bash
.venv\Scripts\python.exe scripts/setup_models.py --smoke-test
```

| Model | Role | Size | Expected SHA-256 | Notes |
|---|---|---:|---|---|
| **BirdNET v2.4 FP16** | Acoustic detection + 1024-d fingerprint (`is_perch=False`) | `24.7 MB` | `5C64BA3FFAB264CCBFAFE784896392051A86BE63B0CC507E7683DB7DF114546B` | Auto-downloaded by `birdnet` package |
| **MegaDetector V6** (`MDV6-yolov9-c.pt`) | Animal / person / vehicle boxes **only** (never species ID) | `49.2 MB` | `DAA6CD5D2E3FD52754889CD9C702F73C0349A8388318952E6EAF83E0667543E4` | Auto-downloaded from Zenodo (`15398270`) |
| **BioCLIP 2** (`imageomics/bioclip-2`) | Optional photo species-bank comparison | `1.71 GB` | See `docs/phase2_1_image_bank_setup.md` | Optional; requires `>= 4 GB` free RAM or Colab T4 GPU |

---

## 3. Dataset Portability & Validation

Validate **any** organiser-provided audio, image, or Mission 12 dataset folder before running:
```bash
.venv\Scripts\python.exe scripts/validate_dataset.py --modality audio --dir path/to/audio
.venv\Scripts\python.exe scripts/validate_dataset.py --modality image --dir path/to/images
.venv\Scripts\python.exe scripts/validate_dataset.py --modality mission12 --dir path/to/ghost_raw
```

- **Audio:** Discovers `.wav`, `.flac`, `.ogg`, `.mp3` recursively; verifies readable headers & total duration.
- **Images:** Discovers `.jpg`, `.jpeg`, `.png` recursively; verifies image integrity.
- **Mission 12:** Checks all 6 required CSV schemas (`sites.csv`, `species.csv`, `habitat_by_wave.csv`, `surveys.csv`, `detector_outputs.csv`, `reference_occupancy.csv`) and **never** reads or prints hidden `occupied` labels.

---

## 4. Mission 02 Execution Guide (Live vs Precomputed)

- **Precomputed Phase 6 Archive (zero downloads):** `/mission02` and `/mission02/falsification` load `frontend/public/data/mission02/*.json` (`596` records, `0` cross-modal links, `0` qualifying new-species candidates).
- **Live Audio (`/audio`):** Upload any `WAV/FLAC/OGG/MP3` (or play/analyse curated BirdCLEF 2024 samples if installed in `data/v2/audio_files/`). BirdNET similarity scores are **never** probabilities of truth.
- **Live Photo (`/photo`):** Upload any `JPG/PNG` (or analyse CCT20 samples if installed in `data/images/raw/`). MegaDetector draws bounding boxes **only**; BioCLIP 2 deferral is disclosed transparently.
- **Full Evidence Lab (`/lab`):** Supports HDBSCAN batch grouping (`sklearn.cluster.HDBSCAN`, minimum 4 unfamiliar items, strict per-modality separation). Live results remain **in memory only**.

---

## 5. Mission 12 Execution Guide (Dataset-Size Portable)

Hardcoded `60/60`, `2,400`, and `20`-site assertions have been generalised to validate **non-empty disjoint `CAL`/`BLIND` partitions**, **exact dynamic grid sizes (`len(sites) × len(species) × len(waves)`)**, **zero `BLIND` label leakage**, and **budget `<= 30.0` units**.

Run Stage 1 on any valid raw folder:
```bash
.venv\Scripts\python.exe scripts/run_ghost_stage1.py --input-dir path/to/raw --output-dir path/to/out
```
Remaining stages (`run_ghost_stage1_1_partition.py` through `run_ghost_stage7_expedition.py`) and `scripts/export_frontend_data.py` regenerate all outputs and React JSON exports without editing source code.

---

## 6. Known Limitations & Honest Boundaries
- **Fresh-machine online download test:** `setup_models.py` download branches require internet access to Zenodo/HuggingFace; in this offline audit sandbox we verified SHA-256 checksums on cached weights and clean offline fallback.
- **BioCLIP 2:** Deferred on machines with `< 4 GB` free RAM (`0.93 GB` free on the development laptop).
- **Copyrighted / restricted raw media:** `data/v2/audio_files/` (BirdCLEF 2024) and `data/ghost/raw/` (competition data incl. `reference_occupancy.csv`) remain gitignored. When missing, `/audio` and `/photo` show genuine saved Phase 6 records via `/api/demo-results` stamped `NOT live AI`.
- **`/evidence` route:** Remains a hidden layout placeholder.
