# ARANYA — Person 3 Setup Guide (BioCLIP 2 on Second Laptop)

This guide walks **Person 3** through cloning the repository, recreating Person 2's verified camera-trap animal crops (since raw images/crops and large model weights are excluded from Git), running **official BioCLIP 2 (`imageomics/bioclip-2`)**, verifying the outputs, and pushing results back to GitHub.

> **Do NOT modify Person 1 or Person 2 scripts, outputs, or `backups/person1_audio_completed/`.**

---

## 1. Prerequisites

- **Python:** `3.11`–`3.13` (Persons 1 & 2 tested on **`Python 3.13.4`**, Windows 11).
- **Disk space:** At least `5 GB` free (BioCLIP 2 weights = **`1.71 GB`**, MegaDetector V6 weights = `51.6 MB`, 25 CCT20 images = `8.65 MB`).
- **RAM:** Recommend **`>= 3.5 GB` free physical RAM** for CPU inference with `imageomics/bioclip-2` (`ViT-L/14`, FP32, `batch_size=1`, estimated steady peak `~2.3–2.6 GB`, transient load peak `~2.8–3.2 GB`). GPU with `>= 4 GB` VRAM makes inference much faster if available.
- **Git:** Installed and signed in to GitHub.

---

## 2. Clone the Repository

```powershell
git clone https://github.com/manasipatil-git/Aranya.git
cd Aranya
```

Read these before writing code:
- [`docs/aranya_integration_schema.md`](aranya_integration_schema.md)
- [`docs/falsification_engine_input_schema.md`](falsification_engine_input_schema.md)
- [`outputs/images/image_detection_smoke_test.md`](../outputs/images/image_detection_smoke_test.md)

---

## 3. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

---

## 4. Install Minimal Dependencies (Avoid Conflicts)

```powershell
# Core data + PyTorch (CPU example; use CUDA wheel if you have an NVIDIA GPU)
pip install pandas numpy pillow requests tqdm opencv-python
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps ultralytics PytorchWildlife==1.3.1

# BioCLIP 2 minimal runtime (does NOT modify torch/torchvision)
pip install open_clip_torch timm ftfy huggingface_hub safetensors
```

*(You do **not** need to install `birdnet`, `kaggle`, `gradio`, `torchaudio`, or `tensorflow` for Person 3's task.)*

---

## 5. Obtain Excluded Assets (Legitimate Sources)

Raw images, animal crops, full dataset metadata, and model weights are excluded from Git for repository size and licensing compliance:

### A. CCT20 Metadata JSON (`~9 MB` zip — Caltech Camera Traps / LILA Science)
```powershell
New-Item -ItemType Directory -Force -Path "data\images" | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip" `
  -OutFile "data\images\caltech_camera_traps.json.zip"
Expand-Archive -Path "data\images\caltech_camera_traps.json.zip" -DestinationPath "data\images" -Force
```

Respect the Caltech Camera Traps license (CDLA-Permissive): https://lila.science/datasets/caltech-camera-traps

### B. Recreate the Exact 25 Sample Images + 20 Verified Animal Crops
```powershell
python scripts/select_and_download_cct20.py
python scripts/download_megadetector_weights.py
python scripts/run_megadetector.py
python scripts/verify_image_outputs.py
```

*Note:* Running `run_megadetector.py` deterministically regenerates the exact `20` crops under `data/images/crops/` and confirms the original `25` SHA-256 checksums match `data/images/sample_image_metadata.csv`.

*(Check `outputs/images/megadetector_detections.csv` — do **not** commit unintended changes if CSV formatting matches; check `git status` after running.)*

### Optional: BirdCLEF 2024 (Only Needed If Re-running Person 1)
Not required for Person 3. To obtain legitimately: accept rules at https://www.kaggle.com/competitions/birdclef-2024/rules, authenticate locally with `kaggle auth login`, and download `train_metadata.csv` + individual recordings via `scripts/download_sample_audio.py`.

---

## 6. Install & Test Official BioCLIP 2 (`imageomics/bioclip-2`)

- Official Hugging Face repo: https://huggingface.co/imageomics/bioclip-2
- Expected download size: **`1,710.52 MB` (`1.71 GB`)** for `open_clip_model.safetensors` (+ `~3.6 MB` tokenizer/config).
- Inspected revision SHA: `2957b322090f9cb17ae72c71981c7218a28d81e0`
- **Never** substitute or mislabel `imageomics/bioclip` (v1, `598.60 MB`) embeddings as BioCLIP 2.

Quick smoke test on **2 actual Person 2 crops** first (`batch_size=1`):
1. Load `hf-hub:imageomics/bioclip-2` with `open_clip.create_model_and_transforms(...)`.
2. Load two crops from `outputs/images/megadetector_detections.csv` (where `crop_filename` is non-null).
3. Apply the model's `preprocess` transform, run under `torch.inference_mode()`, L2-normalize.
4. Check embedding shape, `dtype=float32`, finite values, and L2 norm ≈ `1.0`.

---

## 7. Required Person 3 Deliverables

Process **all `20` verified animal crops** — including all **3** bobcat crops (`:det0`, `:det1`, `:det2` from `593735c1-23d2-11e8-a6a3-ec086b02610b.jpg`). **Never** deduplicate by parent `image_filename`.

Create:
1. `outputs/images/bioclip_embeddings.npy`
   - `dtype=float32`, shape `(20, D)`, all finite, L2-normalized for cosine similarity.
2. `outputs/images/image_embedding_index.csv`
   - Required columns: `embedding_row` (`0..19`), `observation_id` (carried verbatim from Person 2's `CROP:...`), `crop_filename`, `image_filename`, `embedding_dim`, `model_name`, `model_version` (include exact HF revision SHA), `is_l2_normalized`, `processing_status`.
3. `outputs/images/image_embedding_smoke_test.md`
   - Counts, exact model & revision, dimensions, runtime, memory usage, limitations, and Falsification Engine handover notes.
4. `scripts/verify_image_embeddings.py`
   - Checks every indexed crop exists, 1 embedding per crop, exact row alignment, no duplicate `crop_filename` rows, finite values, consistent dimensions, recorded model metadata, and explicit error documentation.

Keep in mind for the Falsification Engine:
- Do **not** treat visual outliers as new species.
- Keep MegaDetector `detection_confidence` separate from BioCLIP embedding similarity.
- Do **not** link CCT20 image embeddings to BirdCLEF 2024 audio recordings.

---

## 8. Verify, Commit, and Push Person 3's Work

```powershell
python scripts/verify_image_embeddings.py
git status
git pull origin main
git add scripts/ outputs/images/bioclip_embeddings.npy outputs/images/image_embedding_index.csv outputs/images/image_embedding_smoke_test.md
git commit -m "feat: add verified BioCLIP 2 image embeddings"
git push origin main
```

Never commit `.venv/`, `models_cache/`, `data/images/raw/`, `data/images/crops/`, `*.safetensors`, `*.pt`, or credentials.
