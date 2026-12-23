# ARANYA Phase 5.1 — Google Colab Guide for BioCLIP 2 Degradation Evaluation

> **Why `--manifest-csv` instead of the 20 local crops?** Inspection showed **7 of the 20 local crops overlap `bank_obs_ids`**, **1 is labeled `empty`**, and only **2 are held-out (`raccoon`)**. Running `--manifest-csv` on `data/v2/image_manifest.csv` evaluates the **leak-proof `test` (`240` known) + `held_out_test` (`240` `cat`/`raccoon`) = `480` CCT20 frames** (~394 detected crops, **0** bank overlap enforced by the script).

- **BioCLIP 2:** `imageomics/bioclip-2` (pinned revision `2957b322090f9cb17ae72c71981c7218a28d81e0`)
- **MegaDetector V6:** `MDV6-yolov9-c.pt` (`SHA-256: daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4`)
- **Frozen thresholds (NO test tuning):**
  - Phase 2 `val_q10` `top1_proto_sim`: `0.85655`
  - Phase 3 `youden_loso` `nn_sim`: `0.921625`

## Cell 1 — Verify T4 GPU
Select **Runtime → Change runtime type → T4 GPU → Save**, then run:
```python
import torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
```

## Cell 2 — Install Minimal Dependencies (Preserve CUDA PyTorch)
```bash
!pip install -q open_clip_torch timm huggingface_hub ultralytics pandas pillow requests psutil
```

## Cell 3 — Upload the 3 Files from Desktop `ARANYA_COLAB_P51_UPLOAD`
Use Colab's **Files** panel (or `files.upload()`) to upload into `/content/`:
1. `run_bioclip2_degradation_colab.py`
2. `image_manifest.csv`
3. `image_species_bank.npz`

Verify checksums:
```bash
!sha256sum /content/run_bioclip2_degradation_colab.py /content/image_manifest.csv /content/image_species_bank.npz
```

## Cell 4 — Run Leak-Proof BioCLIP 2 Degradation Evaluation
```bash
!python /content/run_bioclip2_degradation_colab.py \
  --manifest-csv /content/image_manifest.csv \
  --bank-npz /content/image_species_bank.npz \
  --md-weights /content/MDV6-yolov9-c.pt \
  --out-dir /content/aranya_p51_bioclip2 \
  --batch-size 32
```

## Cell 5 — Inspect Checksums & Download ZIP
```bash
!cat /content/aranya_p51_bioclip2/bioclip2_degradation_SHA256.txt
!cd /content && zip -r ARANYA_P51_BIOCLIP2_DEGRADATION.zip aranya_p51_bioclip2/
from google.colab import files
files.download("/content/ARANYA_P51_BIOCLIP2_DEGRADATION.zip")
```

Save the downloaded ZIP into `Downloads/` and let the assistant verify every SHA-256 checksum and integrate it under `outputs/v3/p5_1/bioclip2_colab/`.
