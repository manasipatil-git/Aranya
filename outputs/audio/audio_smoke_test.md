# ARANYA — Person 1 Audio Pipeline Smoke Test Report

## Status Summary

- **Dataset:** BirdCLEF 2024 (`birdclef-2024`), Western Ghats / Nilgiris subset (`10.63–11.63°N`, `75.96–77.12°E`).
- **Recordings processed:** `20 / 20` individual `.ogg` files (`20` distinct species, `4.05 MB` total). No full ~23 GB archive was downloaded.
- **Audio readability / usability:** `20 / 20` readable and technically usable (`32,000 Hz`, mono `OGG`, duration `5.07–73.17 s`, median `23.69 s`).
- **Model 1 (Known-species ID):** **BirdNET v2.4** (`fp16` TFLite executed via `ai-edge-litert`, `6,522` known species, `48,000 Hz`, `3.0 s` segments).
- **Model 2 (Audio embeddings):** **BirdNET v2.4 embedding fallback** (`1024`-dim mean-pooled, L2-normalized vectors in `birdnet_embeddings.npy`, explicitly tagged `is_perch=False`). **Perch v2 (`perch_embeddings.npy`) has not been run yet** because it requires `tensorflow>=2.20` (`375.1 MB` wheel download) plus the Perch v2 SavedModel on a machine with tight available RAM (`~0.9 GB` free during setup).
- **Clustering:** `sklearn.cluster.HDBSCAN` (precomputed cosine distance `1 - cos_sim`).

---

## Processing Times (CPU)

| Stage | Time | Notes |
|---|---:|---|
| Individual audio download (20 files) | `1m 43s` | Kaggle CLI per-file download (`0` failures) |
| BirdNET v2.4 `fp16` initial download (one-time) | `~155 s` | `53.0 MB` zip cached in `models_cache/birdnet` (gitignored) |
| BirdNET v2.4 prediction (20 files, offline cache) | `13.2 s` | `379` segment-level detections (`threshold=0.05`) |
| BirdNET v2.4 embedding extraction (20 files, offline) | `30.5 s` | Raw `(20, 25, 1024)` → pooled `(20, 1024)` `float32` |

---

## What Worked

1. **Kaggle CLI OAuth + selective download:** Downloaded only `train_metadata.csv` (`5.1 MB`) and 20 individual files (`train_audio/<filename>`).
2. **Audio quality inspection:** Verified all 20 recordings are valid mono `32 kHz` `OGG` files.
3. **BirdNET v2.4 predictions:** `19/20` recordings produced detections `>= 0.05`. **`17/20`** matched the BirdCLEF dataset label's scientific name at Top-1 (`0.645–0.9998` confidence).
4. **Audio embeddings + alignment:** Saved `(20, 1024)` `float32` unit-normalized vectors (`L2 norm = 1.000000`, all finite) with exact filename and contiguous `embedding_row` (`0..19`) alignment across all CSV outputs.
5. **HDBSCAN & similarity analysis:** Off-diagonal pairwise cosine similarities ranged `0.4539–0.7650` (median `0.6027`). HDBSCAN produced identical structure across all 4 tested parameter pairs `(min_cluster_size, min_samples) ∈ {(2,1), (2,2), (3,1), (3,2)}`: **2 clusters (`n=3`, `n=6`) and `11` outliers (`0.55` fraction)**.
6. **Offline reproducibility:** Model runs offline via `BIRDNET_OFFLINE=1` from `models_cache/birdnet`.

---

## What Failed / Was Fixed Along the Way

1. **Kaggle folder nesting:** Initial download script searched only top-level `tmp_dir.iterdir()`, missing `train_audio/<species>/<file>.ogg`. Fixed to use `tmp_dir.rglob("*")`.
2. **BirdNET `unprocessable_inputs` API differences:** Empty NumPy array on prediction results caused ambiguous truth value; method vs attribute on encoding results caused `len()` error. Fixed in both scripts.
3. **Embedding mask shape:** `embeddings_masked` had 2D shape `(n_segs, 1024)`, which initially flattened pooled output to `(20, 1)`. Fixed to collapse mask along feature axis and added explicit `shape == (len(meta), 1024)` assertion.
4. **Perch v2 / TensorFlow 2.22.0:** Dry-run confirmed a `375.1 MB` Windows Python `3.13` wheel exists (`tensorflow-2.22.0-cp313-cp313-win_amd64.whl`), but download was cancelled due to slow connection and tight RAM (`~0.9 GB` free). BirdNET v2.4 embeddings serve as the documented temporary fallback (`is_perch=False`).

---

## Interesting Screening Cases (Not New-Species Claims!)

All 3 non-`known_species` observations received **`ambiguous_insufficient_evidence`**:

| Recording | Dataset Label | BirdNET Top-1 | Conf | HDBSCAN Cluster | NN Cosine Sim | Duration | Notes |
|---|---|---|---:|---:|---:|---:|---|
| `lesyel1/XC366014.ogg` | Lesser Yellownape | *(none ≥ 0.05)* | `0.0000` | `1` | `0.7344` | `5.07 s` | Shortest clip; possible missed call/coverage gap |
| `bkskit1/XC762276.ogg` | Black-winged Kite | Water Rail | `0.7100` | `-1` | `0.6335` | `8.47 s` | Label mismatch; check background species or confusion |
| `ruftre2/XC577951.ogg` | Rufous Treepie | Yellow-billed Babbler | `0.6798` | `0` | `0.6988` | `16.25 s` | Label mismatch; check multi-species foreground |

**Key scientific takeaway (HDBSCAN outliers ≠ unknown species):**  
`gryfra` (*Gray Francolin*, `0.9807` match, `nn_sim=0.6020`) and `emedov2` (*Asian Emerald Dove*, `0.9211` match, `nn_sim=0.6112`) are the **two most isolated recordings and HDBSCAN outliers (`-1`)**, yet BirdNET confidently identifies both.

---

## Software Versions

- Python: `3.13.4` (CPU only; no NVIDIA `nvidia-smi` detected)
- `birdnet`: `1.7.0`
- `ai-edge-litert`: `2.5.0`
- `onnxruntime`: `1.32.0`
- `kaggle`: `2.2.5`
- `pandas`: `2.3.0`
- `numpy`: `2.5.4`
- `scipy`: `1.16.0`
- `scikit-learn`: `1.7.0` (built-in `HDBSCAN`)
- `soundfile`: `0.13.1`

---

## Output Files & Falsification Engine Handoff Schema

| File | Purpose |
|---|---|
| `outputs/audio/audio_metadata.csv` | Original BirdCLEF metadata + verified `local_path` (20 rows) |
| `outputs/audio/audio_quality_report.csv` | Sample rate, channels, duration, peak, RMS, clipping, silence, usability |
| `outputs/audio/birdnet_results.csv` | Top-1 BirdNET prediction, scientific/common names, confidence, label match |
| `outputs/audio/birdnet_segments.csv` | All `379` segment-level detections (`start_time`, `end_time`, `species_name`, `confidence`) |
| `outputs/audio/birdnet_embeddings.npy` | `(20, 1024)` `float32` L2-normalized fallback embeddings (`is_perch=False`) |
| `outputs/audio/audio_embedding_index.csv` | Exact `embedding_row` (`0..19`) → `filename` & model metadata mapping |
| `outputs/audio/audio_similarity_matrix.csv` | `20×20` pairwise cosine similarity matrix |
| `outputs/audio/audio_hdbscan_sensitivity.csv` | HDBSCAN stability across 4 `(min_cluster_size, min_samples)` settings |
| `outputs/audio/audio_investigation_queue.csv` | Preliminary queue with all 8 Section-11 Falsification Engine evidence columns (`ev1_*` to `ev8_*`) + `preliminary_verdict` |
| `outputs/audio/download_log.csv` | Per-file Kaggle download status, size, and error log |

> **Note on `perch_embeddings.npy`:** Not generated yet; intentionally kept distinct from `birdnet_embeddings.npy` so downstream consumers never mistake fallback embeddings for Perch v2.

---

## Known Limitations

1. **Single recording per species (`N=20`):** Repeatability across multiple recordings of the same species (`ev7_repeatability_status`) is currently `untested_single_recording_per_species`, and HDBSCAN naturally treats distinct species as outliers.
2. **Dataset labels ≠ ground truth:** BirdCLEF/Xeno-canto labels can omit loud background species or differ from model Top-1 predictions.
3. **Fallback embeddings:** Embeddings come from BirdNET v2.4 rather than Google Perch v2.
4. **No multimodal link fabricated:** Audio clips are NOT paired with unrelated CCT20 camera-trap images.

---

## Recommended Next Steps

1. **Add multi-recording pairs** (e.g., 2–3 recordings each for 5–6 species, plus 2–3 recordings for the 3 flagged species) so repeatability and cluster stability checks become scientifically meaningful.
2. **Optional Perch v2 upgrade:** On a stronger internet connection / with more free RAM (`>3 GB`), install `tensorflow>=2.20` and run `python scripts/generate_embeddings.py --model perch_v2` to produce true `outputs/audio/perch_embeddings.npy` (without changing any downstream script interface!).
3. **Hand off `outputs/audio/audio_investigation_queue.csv`** and supporting CSVs to the central ARANYA Falsification Engine / Streamlit dashboard.
