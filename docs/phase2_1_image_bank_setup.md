# ARANYA — Phase 2.1 Image Species-Reference Bank Setup Guide

**Status on current laptop:** **BLOCKED by Hardware Preflight Stop Condition**  
Measured on `2026-12-23` before any downloads or model loading:
- **Free physical RAM:** **`0.65 GB / 11.70 GB`** (`94%` memory load) — well below the **`4.0 GB`** required floor (and below Person 3's measured `3.62 GB` BioCLIP 2 CPU peak RSS).
- **Missing runtime packages:** `open_clip_torch`, `timm` (`safetensors==0.5.3` locally vs `0.8.0` verified on Person 3's laptop).
- **Missing weights:** `models_cache/bioclip-2/open_clip_model.safetensors` (`1,710,517,724` bytes / `1.71 GB`, revision `2957b322090f9cb17ae72c71981c7218a28d81e0`).
- **Disk space:** `94.56 GB` free (sufficient).
- **Existing cached models:** `MDV6-yolov9-c.pt` present (`51,572,347` bytes, SHA-256 `daa6cd5d...`).

> **Geographic disclosure:** `data/v2/image_manifest.csv` (`1,440` single-annotation images across `12` classes, `2` held-out: `cat`, `raccoon`) is **CCT20 US California/Southwest camera-trap fauna** — a generic image-recognition evaluation resource, **not** Western Ghats biodiversity.

---

## Option A — Google Colab (Recommended, Free T4 GPU, ~8–12 min total)

1. Open a new Colab notebook with **Runtime → Change runtime type → T4 GPU**.
2. Clone your repo & switch to `m2/p2-species-banks` (upload branch or clone after pushing):
   ```bash
   git clone https://github.com/manasipatil-git/Aranya.git
   cd Aranya
   git checkout m2/p2-species-banks
   ```
   *(If `m2/p2-species-banks` has not been pushed yet, upload `data/v2/image_manifest.csv` and `scripts/build_image_species_bank_v2.py` directly into Colab's `/content/Aranya/` keeping the same paths.)*
3. Install minimal dependencies:
   ```bash
   pip install -q ultralytics open_clip_torch==4.3.0 timm==1.0.32 safetensors==0.8.0 huggingface_hub pandas numpy scikit-learn pillow requests
   ```
4. Download pinned BioCLIP 2 weights (`1.71 GB`):
   ```python
   from huggingface_hub import snapshot_download
   snapshot_download(
       repo_id="imageomics/bioclip-2",
       revision="2957b322090f9cb17ae72c71981c7218a28d81e0",
       local_dir="models_cache/bioclip-2",
       allow_patterns=["open_clip_config.json", "open_clip_model.safetensors"],
   )
   ```
5. Check readiness and run the complete pipeline on GPU:
   ```bash
   python scripts/build_image_species_bank_v2.py --check-ready --device cuda
   python scripts/build_image_species_bank_v2.py --device cuda
   ```
6. Download ONLY the 6 generated output files (do **not** commit raw images, crops, or weights):
   - `outputs/v2/banks/image_species_bank.npz`
   - `outputs/v2/banks/image_embeddings_v2.npz`
   - `outputs/v2/eval/image_recognition.json`
   - `outputs/v2/eval/image_val_predictions.csv`
   - `outputs/v2/eval/image_test_predictions.csv`
   - `outputs/v2/eval/image_confusion_matrix.csv`
   - `outputs/v2/eval/image_recognition_report.md`

---

## Option B — Person 3's 16 GB Laptop (CPU, ~75–95 min total)

Person 3's laptop already has `open_clip_torch 4.3.0`, `timm 1.0.32`, `safetensors 0.8.0`, and cached `models_cache/bioclip-2/`:

1. Close browsers/heavy apps and confirm `>= 4.0 GB` free RAM.
2. Run:
   ```powershell
   .\.venv\Scripts\python.exe scripts/build_image_species_bank_v2.py --check-ready --device cpu
   .\.venv\Scripts\python.exe scripts/build_image_species_bank_v2.py --device cpu
   ```
3. Verify all existing + new tests pass:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
4. Commit the generated outputs (never `data/v2/image_raw/`, `data/v2/image_crops/`, or `models_cache/`) on `m2/p2-species-banks`.
