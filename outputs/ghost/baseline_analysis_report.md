# ARANYA Mission 12 — Stage 2 Detection Baselines & Validation Report

- **Partition used:** **`CAL` only (`60` sites, `2,400` site-species-wave cells; `0` BLIND labels accessed)**
- **Cross-validation:** `5`-fold region-stratified, site-grouped (`12` sites/fold = `4` per region, `seed=42`)
- **Cells excluded due to `0` valid usable surveys:** `0` *(never treated as absence)*
- **Synthetic detector outputs tagged:** `is_synthetic_detector_output = True`
- **Stage 1 outputs modified?** `False`

## 1. Baseline Comparison (5-Fold Out-of-Fold CAL Performance)

| Method | Brier Score (95% Site Bootstrap CI) | Precision | Recall | FPR | ECE (5-bin) | Calib Bias | W3–W0 Trend MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_a_any_report` | 0.2546 (`[0.2375, 0.2725]`) | 0.680 | 0.920 | 0.428 | 0.2546 | +0.1754 | 0.1433 |
| `baseline_b_repeated_k2` | 0.1821 (`[0.1646, 0.2029]`) | 0.873 | 0.742 | 0.107 | 0.1821 | -0.0746 | 0.1433 |
| `baseline_b_repeated_k3` | 0.2504 (`[0.2263, 0.2746]`) | 0.953 | 0.522 | 0.026 | 0.2504 | -0.2246 | 0.1367 |
| `baseline_b_repeated_k4` | 0.3421 (`[0.3141, 0.3708]`) | 0.992 | 0.314 | 0.002 | 0.3421 | -0.3396 | 0.1267 |
| `baseline_c_simple_occupancy_no_fp` | 0.2487 (`[0.2312, 0.2669]`) | 0.680 | 0.920 | 0.428 | 0.2355 | +0.1948 | 0.1359 |

## 2. Why Baseline C (No-FP Simplified Occupancy) Fails on Phantom Detections

Baseline C assumes false-positive rate $p_{10} = 0$. Therefore, **any single false-positive detector report forces posterior occupancy $\Pr(z=1 \mid \text{data}) = 1.0$**, driving high false-positive rates and positive calibration bias ("ghost occupancy"). Stage 3 must explicitly model false positives ($p_{10} > 0$) and environmental/firmware/effort covariates.

## 3. Monitoring Effort & Observational Patterns (`CAL` Only — Non-Causal!)

| Dimension | Category | Surveys | Valid effort | Zero effort | Missing effort | Pos. report rate (valid) | Missing score rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wave` | `W0` | 720 | 94.31% | 3.61% | 1.25% | 0.166 | 4.68% |
| `wave` | `W1` | 720 | 93.33% | 5.14% | 1.11% | 0.152 | 6.43% |
| `wave` | `W2` | 720 | 88.47% | 10.14% | 0.97% | 0.159 | 11.18% |
| `wave` | `W3` | 720 | 87.78% | 10.83% | 0.83% | 0.138 | 11.85% |
| `region` | `CENTRAL` | 960 | 91.87% | 7.08% | 0.73% | 0.144 | 8.18% |
| `region` | `NORTH` | 960 | 88.96% | 9.27% | 0.94% | 0.126 | 10.33% |
| `region` | `SOUTH` | 960 | 92.08% | 5.94% | 1.46% | 0.191 | 7.09% |
| `modality` | `audio` | 1440 | 90.49% | 7.71% | 1.11% | 0.182 | 8.78% |
| `modality` | `camera` | 1440 | 91.46% | 7.15% | 0.97% | 0.126 | 8.29% |
| `firmware` | `F1` | 2080 | 91.25% | 7.16% | 1.01% | 0.140 | 8.31% |
| `firmware` | `F2` | 800 | 90.25% | 8.13% | 1.12% | 0.189 | 9.12% |
| `time_of_day` | `dawn` | 960 | 91.15% | 7.08% | 1.15% | 0.169 | 8.17% |
| `time_of_day` | `day` | 960 | 90.21% | 8.23% | 1.04% | 0.131 | 9.23% |
| `time_of_day` | `night` | 960 | 91.56% | 6.98% | 0.94% | 0.161 | 8.21% |

> **Non-causal safeguard:** Differences across `F1` vs `F2` firmware, modalities, waves, and times of day are observational only — firmware is NOT claimed to *cause* detection changes. Occupancy is NOT animal abundance.
