# ARANYA Phase 5 — Controlled Degradation Experiment Report

- **Generated (UTC):** `2026-12-23T20:10:21Z`
- **Synthetic isolation:** Every degraded copy carries `is_synthetic=true` and was processed strictly inside a temporary directory / memory — **never** written into `data/`, real reference banks, calibration sets, or the real evidence ledger.
- **No test tuning:** Audio re-inference used frozen Phase 3 threshold `proto_margin @ 0.036451`.

## 1. Audio Degradation Experiment — Real BirdNET v2.4 Re-Inference

- **Model:** `BirdNET-v2.4-fp16-litert-fallback` (`is_perch=False`)
- **Selection:** 10 known test recordings (clean-correct baseline) + 5 held-out test recordings (`MAX_AUDIO_SEC = 20.0 s`).
- **Total waveforms encoded:** 105 (90 synthetic degraded) in 62.5s (load 0.0s).

| Degradation | Level | `is_synthetic` | Mean SNR proxy (dB) | Mean clipping | Known raw Top-1 | Known e2e acc | Known FRR | Unknown rej (TPR) | `noise_or_artefact` n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean_control` | `none` | `False` | 21.9 | 0.0000 | 100.00% | 90.00% | 10.00% | 100.00% | 4 |
| `additive_broadband_noise` | `snr_10dB` | `True` | 13.9 | 0.0000 | 100.00% | 80.00% | 20.00% | 100.00% | 3 |
| `additive_broadband_noise` | `snr_0dB` | `True` | 6.7 | 0.0001 | 100.00% | 90.00% | 10.00% | 100.00% | 0 |
| `additive_broadband_noise` | `snr_-5dB` | `True` | 3.7 | 0.0001 | 100.00% | 50.00% | 50.00% | 100.00% | 0 |
| `hard_clipping_distortion` | `clip_50pct` | `True` | 21.8 | 0.0039 | 100.00% | 90.00% | 10.00% | 100.00% | 1 |
| `hard_clipping_distortion` | `clip_25pct` | `True` | 20.7 | 0.0278 | 100.00% | 20.00% | 80.00% | 100.00% | 12 |
| `hard_clipping_distortion` | `clip_10pct` | `True` | 16.6 | 0.1105 | 100.00% | 0.00% | 100.00% | 100.00% | 15 |

> **Honest note on `clean_control` (`noise_or_artefact` n = 4):** Four of the 15 clean 20-second control clips triggered `corrupt_signal` (`silence_ratio >= 0.90` at absolute RMS `< 0.01`) because real BirdCLEF field recordings can have quiet backgrounds and sparse calls. Interestingly, adding broadband noise at `0 dB` and `-5 dB` lifted frame RMS above `0.01`, reducing silence-triggered flags from 4 to 0 — illustrating why relative SNR/activity gating should replace global RMS silence thresholds in a future iteration. Meanwhile, raw BirdNET v2.4 Top-1 accuracy stayed 100.00% on these 10 clean-correct samples across tested levels, while clipping `>= 1%` (`clip_25pct`, `clip_10pct`) reliably triggered objective `confirmed_artefact` distortion gating.

## 2. Image Degradation Experiment — Quality-Indicator Response

- **Source crops:** 20 real local MegaDetector V6 animal crops (`260` variants assessed, `240` synthetic degraded).
- **BioCLIP 2 degraded-crop re-inference status:** **`blocked_insufficient_local_ram`** (available RAM `1.3 GB` < required `4.0 GB`; `open_clip_torch`, `timm`, and weights absent locally). **Zero image recognition numbers under degradation were fabricated.**

| Degradation | Level | `is_synthetic` | Mean min side (px) | Mean Lap. var | Mean lum. | Poor/unusable rate | `ambiguous` gate rate | `noise_or_artefact` n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean_control` | `none` | `False` | 224 | 282.0 | 71.7 | 50.00% | 50.00% | 0 |
| `gaussian_blur` | `blur_r1` | `True` | 224 | 22.4 | 71.3 | 95.00% | 95.00% | 0 |
| `gaussian_blur` | `blur_r3` | `True` | 224 | 1.9 | 71.7 | 100.00% | 100.00% | 0 |
| `gaussian_blur` | `blur_r6` | `True` | 224 | 1.2 | 71.8 | 100.00% | 100.00% | 0 |
| `brightness_reduction` | `bright_50pct` | `True` | 224 | 71.5 | 35.6 | 90.00% | 90.00% | 0 |
| `brightness_reduction` | `bright_25pct` | `True` | 224 | 18.8 | 17.6 | 100.00% | 100.00% | 0 |
| `brightness_reduction` | `bright_10pct` | `True` | 224 | 4.0 | 6.7 | 100.00% | 100.00% | 0 |
| `synthetic_obstruction` | `obs_20pct` | `True` | 224 | 288.9 | 60.6 | 100.00% | 100.00% | 0 |
| `synthetic_obstruction` | `obs_40pct` | `True` | 224 | 237.7 | 49.9 | 100.00% | 100.00% | 0 |
| `synthetic_obstruction` | `obs_60pct` | `True` | 224 | 188.1 | 38.6 | 100.00% | 100.00% | 0 |
| `downsample_low_res` | `scale_0.5` | `True` | 112 | 242.9 | 71.8 | 85.00% | 85.00% | 0 |
| `downsample_low_res` | `scale_0.25` | `True` | 56 | 400.4 | 71.8 | 100.00% | 100.00% | 0 |
| `downsample_low_res` | `scale_0.125` | `True` | 28 | 602.5 | 71.7 | 100.00% | 100.00% | 0 |
