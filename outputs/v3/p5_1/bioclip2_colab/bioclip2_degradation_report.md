# ARANYA Phase 5.1 — BioCLIP 2 Degradation Evaluation Report (GPU)

- **GPU:** `Tesla T4` (`cuda`)
- **BioCLIP 2 revision:** `2957b322090f9cb17ae72c71981c7218a28d81e0`
- **Dataset counts:** `{"n_manifest_test_known": 240, "n_manifest_held_out_unknown": 240, "n_detected_known": 191, "n_detected_unknown": 203, "n_no_det_known": 49, "n_no_det_unknown": 37, "n_download_or_decode_error": 0}` (`0` bank overlap verified)
- **Runtime:** load `8.1s`, encode `308.9s` (`5122` total predictions)

| Degradation | Level | `is_synthetic` | Top-1 (cond) | Top-5 (cond) | Top-1 (e2e) | P3 Known FRR | P3 Unk Rej (TPR) | P3 Unk Acc (FPR) | P3 Abstain |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean_control` | `none` | `False` | 68.59% | 91.62% | 54.58% | 38.22% | 61.08% | 38.92% | 50.00% |
| `gaussian_blur` | `blur_r1` | `True` | 64.40% | 89.53% | 51.25% | 61.26% | 75.86% | 24.14% | 68.78% |
| `gaussian_blur` | `blur_r3` | `True` | 46.60% | 86.39% | 37.08% | 84.29% | 91.63% | 8.37% | 88.07% |
| `gaussian_blur` | `blur_r6` | `True` | 28.27% | 78.01% | 22.50% | 95.81% | 97.54% | 2.46% | 96.70% |
| `brightness_reduction` | `bright_50pct` | `True` | 63.87% | 92.15% | 50.83% | 41.36% | 62.07% | 37.93% | 52.03% |
| `brightness_reduction` | `bright_25pct` | `True` | 59.16% | 87.96% | 47.08% | 57.59% | 73.89% | 26.11% | 65.99% |
| `brightness_reduction` | `bright_10pct` | `True` | 40.84% | 76.96% | 32.50% | 86.39% | 94.58% | 5.42% | 90.61% |
| `synthetic_obstruction` | `obs_20pct` | `True` | 63.35% | 89.01% | 50.42% | 47.64% | 69.95% | 30.05% | 59.14% |
| `synthetic_obstruction` | `obs_40pct` | `True` | 55.50% | 85.86% | 44.17% | 66.49% | 80.79% | 19.21% | 73.86% |
| `synthetic_obstruction` | `obs_60pct` | `True` | 42.93% | 81.15% | 34.17% | 81.15% | 92.12% | 7.88% | 86.80% |
| `downsample_low_res` | `scale_0.5` | `True` | 63.87% | 91.10% | 50.83% | 53.93% | 69.95% | 30.05% | 62.18% |
| `downsample_low_res` | `scale_0.25` | `True` | 53.93% | 87.43% | 42.92% | 70.68% | 84.73% | 15.27% | 77.92% |
| `downsample_low_res` | `scale_0.125` | `True` | 36.13% | 83.77% | 28.75% | 90.05% | 93.60% | 6.40% | 91.88% |
