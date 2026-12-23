# ARANYA Phase 5 — Image Quality Assessment Report

- **Generated (UTC):** `2026-12-23T20:09:08Z`
- **Geographic disclosure:** CCT20 is **US California/Southwest camera-trap fauna — NOT Western Ghats biodiversity**.
- **Scope note:** Pixel-level image quality metrics were computed on the **25 local raw CCT20 images** (`data/images/raw/`) and **20 local MegaDetector V6 animal crops** (`data/images/crops/`). The 1,440-image Phase 2.1 manifest raw JPEGs/crops were processed on Google Colab and are not stored locally, so full 1,440-row end-to-end metrics are evaluated from the verified Colab outputs (`outputs/v2/banks/image_embeddings_v2.npz`, `outputs/v2/eval/image_test_predictions.csv`).
- **Protected outputs modified?** None.

## 1. Quality Tier Distribution

| Asset type | `good` | `caution` | `poor` | `unusable` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `raw_frame` | 18 | 3 | 4 | 0 | 25 |
| `animal_crop` | 1 | 9 | 10 | 0 | 20 |

## 2. Animal Crop Metric Summary (`n = 20`)

| Metric | Min | Median | Mean | Max |
| --- | ---: | ---: | ---: | ---: |
| `min_side_px` | 68 | 210 | 223.5 | 487 |
| `laplacian_variance` | 23.89 | 89.17 | 282.04 | 1731.40 |
| `motion_blur_anisotropy` | 1.008 | 1.173 | 1.188 | 1.369 |
| `mean_luminance` | 23.28 | 51.77 | 71.74 | 179.71 |
| `local_contrast_std` | 6.76 | 21.67 | 24.89 | 80.18 |
| `crop_area_fraction` | 0.00273 | 0.01944 | 0.03337 | 0.13811 |
| `md_confidence` | 0.3051 | 0.8104 | 0.7377 | 0.9522 |

## 3. Animal Crop Quality Flags

| Flag | Count | Share |
| --- | ---: | ---: |
| `moderate_defocus_blur` | 12 | 60.0% |
| `possible_obstruction_or_low_contrast` | 9 | 45.0% |
| `edge_truncation:1_edges` | 6 | 30.0% |
| `underexposed_dark` | 5 | 25.0% |
| `small_animal_crop` | 4 | 20.0% |
| `low_resolution` | 3 | 15.0% |
| `poor_detector_confidence` | 2 | 10.0% |
| `severe_defocus_blur` | 2 | 10.0% |
| `edge_truncation:2_edges` | 1 | 5.0% |

## 4. Scientific Safeguard

Image quality flags (`severe_defocus_blur`, `low_resolution`, `edge_truncation`, `possible_obstruction_or_low_contrast`, `poor_detector_confidence`) are **technical limitations**, never evidence that an animal is absent or that the observation is environmental noise. Poor-quality animal crops gate to `ambiguous_insufficient_evidence`.
