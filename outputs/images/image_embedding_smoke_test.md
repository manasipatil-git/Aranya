# ARANYA — Person 3 Image Embedding Smoke Test (BioCLIP 2)

## Summary

All **`20` verified MegaDetector V6 animal crops** from Person 2's CCT20 sample were embedded offline on CPU using the **official BioCLIP 2 (`imageomics/bioclip-2`)** model at the pinned Hugging Face revision. **All `3` bobcat crops** from multi-animal photo `593735c1-23d2-11e8-a6a3-ec086b02610b.jpg` (`:det0`, `:det1`, `:det2`) are preserved as separate rows with verbatim `observation_id` values carried over from `outputs/images/megadetector_detections.csv`.

- **Status:** `20/20` crops embedded (`ok: 20`, `skipped: 0`, `error: 0`)
- **Model:** `imageomics/bioclip-2` (**NOT** `imageomics/bioclip` v1)
- **Pinned revision SHA:** `2957b322090f9cb17ae72c71981c7218a28d81e0`
- **Weights file:** `models_cache/bioclip-2/open_clip_model.safetensors` (`1,710,517,724` bytes / `1,710.52 MB`; excluded from Git)
- **Embedding matrix:** `outputs/images/bioclip_embeddings.npy` (`61,568` bytes, shape **`(20, 768)`**, dtype **`float32`**, all finite, unit L2-normalized)
- **Embedding index:** `outputs/images/image_embedding_index.csv` (`20` rows, contiguous `embedding_row` `0..19`)
- **Script:** `scripts/run_bioclip2.py`
- **Verification:** `scripts/verify_image_embeddings.py`

---

## Software Environment

| Component | Version / Setting |
| --- | --- |
| **OS / Platform** | Windows 11 (`10.0.26300`), 16 logical cores, `15.82 GB` RAM |
| **Python** | `3.13.1` (`.venv`) |
| **PyTorch / torchvision** | `2.7.1+cpu` / `0.22.1+cpu` |
| **open_clip_torch** | `4.3.0` |
| **timm** | `1.0.32` |
| **safetensors** | `0.8.0` |
| **Inference settings** | `device=cpu`, `precision=fp32`, `batch_size=1`, `threads=4`, `HF_HUB_OFFLINE=1` |

*(Minimal BioCLIP 2 dependencies only; `birdnet`, `kaggle`, `gradio`, `torchaudio`, and `tensorflow` were not installed.)*

---

## 2-Crop CPU Smoke Test vs Full 20-Crop Run

| Metric | 2-Crop Smoke Test (`--smoke-test`) | Full Run (`20` crops) |
| --- | --- | --- |
| **Crops processed** | `2` | **`20`** (`20 ok, 0 error`) |
| **Model load time** | `6.30 s` | `5.08 s` |
| **Total inference time** | `2.48 s` | `27.09 s` |
| **Mean / median time per crop** | `1,228.8 ms` / `1,228.8 ms` | `1,353.5 ms` / `1,324.0 ms` |
| **RSS before load** | `347.70 MB` | `347.59 MB` |
| **RSS after load (steady)** | `1,989.80 MB` | `1,990.41 MB` |
| **RSS after inference** | `2,012.75 MB` | `2,023.76 MB` |
| **Peak RSS (transient load peak)** | `3,621.03 MB` | `3,621.62 MB` |
| **Peak pagefile usage** | `6,226.45 MB` | `6,226.34 MB` |
| **System RAM available (before → after)** | `3,125.45 MB` → `2,157.74 MB` | `3,506.75 MB` → `1,643.17 MB` |

*No memory growth leak occurred during inference: steady RSS stayed at `~1.99–2.02 GB` across all 20 crops after the `~3.54 GB` transient model load peak.*

---

## Embedding Quality & Sanity Checks

- **Shape & dtype:** `(20, 768)`, `float32`
- **All values finite:** `True`
- **Value range:** `[-0.186364, 0.140161]`
- **L2 norm range:** `[1.000000, 1.000000]` (exact float32 min `0.99999994`, max `1.0`)
- **Off-diagonal pairwise cosine similarity:** min `0.5666`, median `0.7286`, max `0.9619`
- **No duplicate/identical vectors across distinct crops:** Verified (`max off-diag < 0.9999`)
- **Top-1 nearest-neighbor same dataset label (unsupervised visual check only):** `6/20` (note: many pairs only have `1–2` crops per category, and night/grayscale IR lighting strongly shapes raw cosine similarity)

### Notable Multi-Crop Bobcat Similarities (`593735c1-23d2-11e8-a6a3-ec086b02610b.jpg`)

| Pair | Cosine Similarity |
| --- | --- |
| `...:det0` vs `...:det1` | **`0.9619`** |
| `...:det0` vs `...:det2` | `0.7263` |
| `...:det1` vs `...:det2` | `0.7393` |

Other high same-label cross-image nearest neighbors: `fox ↔ fox` (`0.9204`) and `bird ↔ bird` (`0.9170`). The `empty`-labeled MegaDetector animal crop (`5911d8c4-23d2-11e8-a6a3-ec086b02610b.jpg`, row `19`) had a lower nearest-neighbor similarity (`0.7911`).

---

## Upstream Reproduction Note (Person 2)

To recreate the excluded raw assets locally before running BioCLIP 2:
- Downloaded CCT20 metadata archive (`caltech_camera_traps.json.zip`, `9.01 MB`) from LILA Science.
- Recreated all `25/25` raw sample images (`8.65 MB`, SHA-256 verified unchanged against `data/images/sample_image_metadata.csv`).
- Downloaded MegaDetector V6 weights (`MDV6-yolov9-c.pt`, `51,572,347` bytes) and deterministically regenerated all `20` animal crops under `data/images/crops/` (35.2 s).
- Restored Person 2's committed `outputs/images/megadetector_detections.csv` after reproduction (only difference was a `0.0001` CPU FP rounding delta on a non-animal `vehicle` detection: `0.2001` vs `0.2002`). Person 1 and Person 2 tracked outputs remain unmodified.

---

## Limitations & Falsification Engine Handover Notes

1. **No new-species claims:** Low cosine similarity or visual outlier status in this `20`-crop sample reflects lighting, crop size/framing, partial occlusion, or camera-trap IR effects — **never** evidence of a new or undescribed species.
2. **Keep scores separate:** Do **not** merge or average MegaDetector `detection_confidence` (object-presence confidence) with BioCLIP 2 cosine similarity (visual representation similarity).
3. **Zero cross-modal linking:** Do **not** link CCT20 camera-trap image embeddings to BirdCLEF 2024 audio recordings (`outputs/audio/birdnet_embeddings.npy`). The two datasets come from independent deployments, sensors, locations, and timestamps.
4. **MegaDetector vs CCT20 label disagreement:** Row `19` (`CROP:cct20:5911d8c4-23d2-11e8-a6a3-ec086b02610b:det0`) carries `dataset_species_label="empty"` from CCT20 while MegaDetector detected an animal (`0.3051`). It is intentionally retained in the embedding matrix for downstream falsification audit rather than dropped silently.
5. **Small sample / no zero-shot text prompts:** These are pure image-encoder embeddings (`encode_image`). No zero-shot species classification scores were generated, and `dataset_species_label` is never used as model input or treated as ground truth.
6. **Hardware note for re-runs:** CPU FP32 inference peaked at `3.62 GB` RSS during model loading (`~2.0 GB` steady). Machines with `< 4 GB` free physical RAM should close background applications before running.
