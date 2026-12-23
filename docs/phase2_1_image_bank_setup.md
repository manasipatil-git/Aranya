# ARANYA — Phase 2.1 Image Species-Reference Bank (Colab Execution Checklist)

> **Who this guide is for:** You do **not** need Python experience. Copy and paste each cell in order into Google Colab and wait for it to finish before moving to the next cell.

---

## 0. Exact Repository, Branch & Model Reference

| Item | Exact Verified Value |
| --- | --- |
| **Branch** | `m2/p2-species-banks` *(local only — **not yet pushed** to GitHub)* |
| **Commit hash** | `8aad08fca8a6f0f69cca3732aabb062ae41ca5b2` (`8aad08f`) |
| **Manifest file** | `data/v2/image_manifest.csv` (`1,440` rows, `12` classes, `2` held-out: `cat`, `raccoon`) |
| **Manifest SHA-256** | `1bd80b5190d8c7a05c74260983cbfd722209a769630a4a404d1ad14e02d76222` |
| **Runner script** | `scripts/build_image_species_bank_v2.py` |
| **Runner SHA-256** | `569d414269359254067381dc97845a5f18196b1f30c5c39555b0bc713749a748` |
| **BioCLIP 2 repo / revision** | `imageomics/bioclip-2` @ `2957b322090f9cb17ae72c71981c7218a28d81e0` |
| **BioCLIP 2 weights file** | `models_cache/bioclip-2/open_clip_model.safetensors` (**exact size: `1,710,517,724` bytes**) |
| **MegaDetector V6 weights** | `models_cache/megadetector/MDV6-yolov9-c.pt` (`51,572,347` bytes, auto-downloaded & SHA-256 verified by script: `daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4`) |
| **Why not run on this laptop?** | Measured free RAM was **`0.65 GB`** (`0.29 GB` on re-check) / `11.70 GB` vs required `>= 4.0 GB` CPU (`3.62 GB` BioCLIP 2 peak RSS), and `open_clip_torch`, `timm`, and BioCLIP 2 weights are missing locally. |

> **Geographic disclosure:** `data/v2/image_manifest.csv` uses **CCT20 US California/Southwest camera-trap fauna**. This is a generic image-recognition evaluation resource — **not** Western Ghats biodiversity.

---

## Option A — Google Colab Checklist (Recommended, Free T4 GPU, ~8–15 min)

### Step 1 — Turn on the Free GPU

1. Go to https://colab.research.google.com/ and click **New notebook**.
2. In the top menu, click **Runtime → Change runtime type**.
3. Under **Hardware accelerator**, select **T4 GPU**, then click **Save**.
4. Run this cell to confirm the GPU is active:

```python
import torch
print("Python OK | torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

**Expected output:** `CUDA available: True` and a GPU name such as `Tesla T4`. If it says `False`, repeat Step 1.2–1.3.

---

### Step 2 — Create Folders & Upload the 2 Input Files

*(Because branch `m2/p2-species-banks` is not pushed to GitHub yet, **do not** run `git clone` for this step — upload the 2 files directly.)*

1. Run this cell to create the exact folder layout:

```python
from pathlib import Path
for folder in [
    "/content/Aranya/data/v2",
    "/content/Aranya/scripts",
    "/content/Aranya/models_cache/bioclip-2",
    "/content/Aranya/outputs/v2/banks",
    "/content/Aranya/outputs/v2/eval",
]:
    Path(folder).mkdir(parents=True, exist_ok=True)
%cd /content/Aranya
!ls -la
```

2. Click the **Files** icon (folder symbol) on the left sidebar of Colab.
3. Upload these **2 files** from your laptop into their matching Colab folders (right-click folder → **Upload**):
   - Your laptop's `data/v2/image_manifest.csv` → `/content/Aranya/data/v2/image_manifest.csv`
   - Your laptop's `scripts/build_image_species_bank_v2.py` → `/content/Aranya/scripts/build_image_species_bank_v2.py`
4. Run this cell to verify both uploaded files match your laptop **byte-for-byte** (SHA-256):

```python
import hashlib
from pathlib import Path

expected = {
    "data/v2/image_manifest.csv": "1bd80b5190d8c7a05c74260983cbfd722209a769630a4a404d1ad14e02d76222",
    "scripts/build_image_species_bank_v2.py": "569d414269359254067381dc97845a5f18196b1f30c5c39555b0bc713749a748",
}
for rel, exp in expected.items():
    p = Path(rel)
    assert p.is_file(), f"MISSING: {rel} — check where you uploaded it!"
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    assert actual == exp, f"SHA-256 MISMATCH for {rel}: {actual}"
    print(f"OK  {rel}  ({p.stat().st_size:,} bytes)")
```

**Expected output:** Both lines start with `OK`.

---

### Step 3 — Install Required Packages (Keep Colab's GPU PyTorch)

Run this cell (takes ~1–2 minutes). It installs only the packages needed by `build_image_species_bank_v2.py` and preserves Colab's CUDA PyTorch:

```bash
!pip install -q ultralytics open_clip_torch==4.3.0 timm==1.0.32 safetensors==0.8.0 huggingface_hub pandas numpy scikit-learn pillow requests
```

Then run this cell to verify every dependency imported cleanly (note: if `pip` reports `open_clip_torch==4.3.0` is unavailable for your Colab runtime, check the available version and document the exact installed version in your report):

```python
import importlib.metadata as im
import torch
for pkg in ["torch", "ultralytics", "open_clip_torch", "timm", "safetensors", "huggingface_hub", "pandas", "numpy", "scikit-learn", "pillow", "requests"]:
    print(f"{pkg:18s}: {im.version(pkg)}")
print("CUDA still available:", torch.cuda.is_available())
```

---

### Step 4 — Download Pinned BioCLIP 2 Weights (`1.71 GB`)

Run this cell to fetch **only** the pinned BioCLIP 2 config and safetensors checkpoint (never v1, never unrelated files):

```python
from pathlib import Path
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="imageomics/bioclip-2",
    revision="2957b322090f9cb17ae72c71981c7218a28d81e0",
    local_dir="/content/Aranya/models_cache/bioclip-2",
    allow_patterns=["open_clip_config.json", "open_clip_model.safetensors"],
)

w = Path("/content/Aranya/models_cache/bioclip-2/open_clip_model.safetensors")
assert w.is_file(), "Weights file missing!"
assert w.stat().st_size == 1_710_517_724, f"Unexpected size: {w.stat().st_size:,}"
print("OK  BioCLIP 2 weights verified:", f"{w.stat().st_size:,} bytes")
```

**Expected output:** `OK  BioCLIP 2 weights verified: 1,710,517,724 bytes`.

---

### Step 5 — Check Readiness (`--check-ready`)

Verified CLI arguments of `scripts/build_image_species_bank_v2.py`:
- `--check-ready` — checks manifest, device, RAM, packages, and pinned BioCLIP 2 weight size (no downloads or inference).
- `--device {auto,cpu,cuda}` — choose `cuda` on Colab GPU (default: `auto`).
- `--model-dir <PATH>` — path to BioCLIP 2 folder (default: `models_cache/bioclip-2`).

Run this cell:

```bash
%cd /content/Aranya
!python scripts/build_image_species_bank_v2.py --check-ready --device cuda --model-dir models_cache/bioclip-2
```

**Expected output:** Ends with `READY to run full CCT20 + MegaDetector V6 + BioCLIP 2 bank build.` Do **not** continue if it prints `BLOCKED`.

---

### Step 6 — Run the Complete Image Species-Reference Bank Build

Run this cell (takes roughly **8–15 minutes** on T4 GPU: downloads `1,440` CCT20 JPEGs, auto-downloads & SHA-256-verifies MegaDetector V6, extracts animal crops, encodes with pinned BioCLIP 2 + zero-shot class prompts, calibrates threshold on `val` only, and evaluates on `test` + `held_out_test`):

```bash
%cd /content/Aranya
!python scripts/build_image_species_bank_v2.py --device cuda --model-dir models_cache/bioclip-2
```

*Keep the browser tab open until the command finishes and prints `Saved: outputs/v2/banks/image_species_bank.npz and outputs/v2/eval/image_recognition.json`.*

---

### Step 7 — Verify All 7 Generated Output Files & Compute SHA-256 Checksums

Run this cell to confirm every required file exists, is non-empty, loads cleanly with `allow_pickle=False`, and prints SHA-256 hashes you can check after downloading:

```python
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

files = [
    "outputs/v2/banks/image_species_bank.npz",
    "outputs/v2/banks/image_embeddings_v2.npz",
    "outputs/v2/eval/image_recognition.json",
    "outputs/v2/eval/image_val_predictions.csv",
    "outputs/v2/eval/image_test_predictions.csv",
    "outputs/v2/eval/image_confusion_matrix.csv",
    "outputs/v2/eval/image_recognition_report.md",
]

manifest_lines = []
for rel in files:
    p = Path(rel)
    assert p.is_file() and p.stat().st_size > 0, f"MISSING or EMPTY: {rel}"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    sz = p.stat().st_size
    print(f"OK  {rel}  ({sz:,} B)  sha256={h}")
    manifest_lines.append(f"{h}  {sz}  {rel}")

# Quick integrity check on NPZ files (strictly allow_pickle=False)
bank = np.load("outputs/v2/banks/image_species_bank.npz", allow_pickle=False)
emb = np.load("outputs/v2/banks/image_embeddings_v2.npz", allow_pickle=False)
assert np.all(np.isfinite(bank["prototypes"])), "Non-finite prototypes!"
assert np.all(np.isfinite(emb["embeddings"])), "Non-finite embeddings!"
assert "cat" not in set(bank["class_names"].tolist())
assert "raccoon" not in set(bank["class_names"].tolist())
print("\nBank classes:", bank["class_names"].tolist())
print("Bank prototypes shape:", bank["prototypes"].shape, "| Embeddings shape:", emb["embeddings"].shape)

# Save checksums alongside outputs for safe transfer verification
Path("outputs/v2/eval/image_bank_colab_SHA256.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
print("\n=== Recognition Summary ===")
print(Path("outputs/v2/eval/image_recognition.json").read_text(encoding="utf-8")[:1500])
```

---

### Step 8 — Zip & Download ONLY the 7 Output Files (+ Checksum File)

**Do NOT download or commit** `data/v2/image_raw/`, `data/v2/image_crops/`, or `models_cache/`.

Run this cell to pack only the verified outputs into one small ZIP (~3–5 MB) and trigger a browser download:

```python
import zipfile
from pathlib import Path
from google.colab import files

to_pack = [
    "outputs/v2/banks/image_species_bank.npz",
    "outputs/v2/banks/image_embeddings_v2.npz",
    "outputs/v2/eval/image_recognition.json",
    "outputs/v2/eval/image_val_predictions.csv",
    "outputs/v2/eval/image_test_predictions.csv",
    "outputs/v2/eval/image_confusion_matrix.csv",
    "outputs/v2/eval/image_recognition_report.md",
    "outputs/v2/eval/image_bank_colab_SHA256.txt",
]
zip_path = Path("/content/aranya_phase2_1_image_outputs.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for rel in to_pack:
        zf.write(rel, arcname=rel)
print(f"Created {zip_path} ({zip_path.stat().st_size:,} bytes)")
files.download(str(zip_path))
```

---

### Step 9 — Safely Copy Files Back Into Your Laptop Repo & Verify

Run these commands in **Windows PowerShell** from your repo root (`Aranya/`):

1. Confirm you are on branch `m2/p2-species-banks` and nothing important is dirty:
   ```powershell
   git branch --show-current
   git status --short
   ```
2. Extract `aranya_phase2_1_image_outputs.zip` (assuming it downloaded to `Downloads`) straight into your repo root — it contains **only** the 7 new `outputs/v2/` files + checksum file, so it will **not** overwrite any Person 1/2/3 or audio-bank outputs:
   ```powershell
   Expand-Archive -Path "$HOME\Downloads\aranya_phase2_1_image_outputs.zip" -DestinationPath "." -Force
   ```
3. Verify SHA-256 checksums of every transferred file match Colab byte-for-byte:
   ```powershell
   Get-Content outputs\v2\eval\image_bank_colab_SHA256.txt | ForEach-Object {
       $parts = $_ -split '\s+', 3
       $actual = (Get-FileHash -Algorithm SHA256 $parts[2]).Hash.ToLower()
       if ($actual -ne $parts[0].ToLower()) {
           Write-Host "MISMATCH: $($parts[2])" -ForegroundColor Red
       } else {
           Write-Host "OK: $($parts[2])" -ForegroundColor Green
       }
   }
   ```
4. Confirm **no** existing Person 1/2/3, audio-bank, or Adaption outputs were touched:
   ```powershell
   git diff -- outputs/audio outputs/images outputs/falsification outputs/adaption outputs/v2/banks/audio_species_bank.npz data/
   ```
   *(Expected output: empty — zero changes.)*
5. Run the full **29-test regression suite**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
   *(Expected output: `29 passed`.)*
6. Delete the temporary ZIP from your `Downloads` folder if desired, and commit **only** the verified `outputs/v2/` files on `m2/p2-species-banks`:
   ```powershell
   git status --short
   git add outputs/v2/banks/image_species_bank.npz outputs/v2/banks/image_embeddings_v2.npz outputs/v2/eval/image_recognition.json outputs/v2/eval/image_val_predictions.csv outputs/v2/eval/image_test_predictions.csv outputs/v2/eval/image_confusion_matrix.csv outputs/v2/eval/image_recognition_report.md outputs/v2/eval/image_bank_colab_SHA256.txt
   git commit -m "feat(phase2.1): add verified CCT20 BioCLIP 2 image species bank and eval"
   ```

---

## Option B — Person 3's 16 GB Laptop (CPU, ~75–95 min total)

Person 3's laptop already has `open_clip_torch 4.3.0`, `timm 1.0.32`, `safetensors 0.8.0`, and cached `models_cache/bioclip-2/`.

1. Close browsers/heavy apps and confirm `>= 4.0 GB` free physical RAM.
2. Run:
   ```powershell
   .\.venv\Scripts\python.exe scripts/build_image_species_bank_v2.py --check-ready --device cpu --model-dir models_cache/bioclip-2
   .\.venv\Scripts\python.exe scripts/build_image_species_bank_v2.py --device cpu --model-dir models_cache/bioclip-2
   ```
3. Run the 29-test regression suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
4. Commit **only** the 7 generated output files (never `data/v2/image_raw/`, `data/v2/image_crops/`, or `models_cache/`) on `m2/p2-species-banks`.

---

## Troubleshooting (Plain-Language Fixes)

- **`BLOCKED: insufficient_free_ram`** — In Colab, make sure Step 1 enabled **T4 GPU** and Step 5 passes `--device cuda`. On a laptop, close Chrome/VS Code tabs until free RAM is `>= 4.0 GB`.
- **`BLOCKED: missing_bioclip2_safetensors_weights`** — Re-run Step 4 and verify the file size prints `1,710,517,724 bytes`.
- **`MISSING: data/v2/image_manifest.csv` in Step 2** — Drag the file inside `/content/Aranya/data/v2/`, not the top-level `/content/` folder.
- **Colab disconnects mid-run** — Re-run Steps 2–6; the script skips already-downloaded images and cached crops automatically.
- **Commit reminder** — Never commit `data/v2/image_raw/`, `data/v2/image_crops/`, `models_cache/`, `.env`, or credentials.
