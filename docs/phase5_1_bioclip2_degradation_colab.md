# ARANYA Phase 5.1 — Google Colab Guide for BioCLIP 2 Degradation Evaluation

> **Why Colab?** The local laptop has `< 1.5 GB` free RAM, no CUDA GPU, and lacks `open_clip_torch`, `timm`, and `imageomics/bioclip-2` weights. This guide runs **genuine** GPU inference using the exact pinned Phase 2.1 model revision without fabricating any metrics locally.

- **Model:** `imageomics/bioclip-2`
- **Pinned Revision:** `2957b322090f9cb17ae72c71981c7218a28d81e0`
- **Frozen thresholds (NO test tuning):**
  - Phase 2 `val_q10` `top1_proto_sim`: `0.85655`
  - Phase 3 `youden_loso` `nn_sim`: `0.921625`

## Step 1 — Select GPU Runtime (T4)
In Google Colab: **Runtime → Change runtime type → T4 GPU → Save**.

```python
import torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
```

## Step 2 — Install Minimal Dependencies (Preserve CUDA PyTorch)
```bash
pip install -q open_clip_torch timm huggingface_hub pandas pillow psutil
```

## Step 3 — Upload Inputs
Upload these files into Colab:
1. `scripts/run_bioclip2_degradation_colab.py`
2. `outputs/v2/banks/image_species_bank.npz`
3. A ZIP of the real animal crop JPEGs (e.g., Phase 2.1 `image_crops/` for full `test`+`held_out_test`, or `data/images/crops/` for the 20 local crops)
4. A metadata CSV with columns: `observation_id,crop_filename,true_class,is_held_out_class`

## Step 4 — Run Genuine Pinned BioCLIP 2 Degradation Evaluation
```bash
python run_bioclip2_degradation_colab.py \
  --crops-dir /content/crops \
  --metadata-csv /content/crop_metadata.csv \
  --bank-npz /content/image_species_bank.npz \
  --out-dir /content/aranya_p51_bioclip2 \
  --batch-size 32
```

## Step 5 — Zip & Transfer Back
```bash
cd /content && zip -r ARANYA_P51_BIOCLIP2_DEGRADATION.zip aranya_p51_bioclip2/
```
Download the ZIP, verify every checksum against `bioclip2_degradation_SHA256.txt`, and place the three files under `outputs/v3/p5_1/bioclip2_colab/`.
