# ARANYA Phase 5.1 — Quality Calibration Corrections Report

- **Generated (UTC):** `2026-12-23T20:25:07Z`
- **Branch:** `m2/p5.1-quality-corrections`
- **Previous Phase 5 outputs modified?** **No** (`outputs/v3/p5/` preserved untouched; all Phase 5.1 outputs live under `outputs/v3/p5_1/`).
- **Adaption AI calls / credits:** `0` (`0` credits).

## 1. Workstream 1 — Adaptive Audio Silence & Activity Detection

Replaced Phase 5's absolute RMS threshold (`frame_rms < 0.01`, `>= 90%`) in `src/quality_v3/audio_activity.py` with:
- **Peak-relative & adaptive noise-floor gating:** frame active iff `frame_db > max(-80 dBFS, p20_noise_floor + 6 dB, max_frame_db - 30 dB)`
- **Short-time RMS distribution:** `p10`, `p20` (noise floor), `p50`, `p90`, `p95`, `max`, dynamic range (`p95 - p10`), crest factor
- **Usable active duration:** `active_duration_sec`, `active_frame_ratio`
- **Objective corruption / artefact rules:** only unreadable/decode error, `< 1.0 s`, true digital silence (`peak < 1e-4`), flat no-event floor (`active_dur < 0.15 s` AND `peak_above_floor < 6 dB`), or severe clipping (`>= 1%`).

### 1.1 Old vs New Across All 300 Real BirdCLEF 2024 Recordings

| Tier | Phase 5 (Absolute RMS `< 0.01`) | Phase 5.1 (Adaptive Activity) |
| --- | ---: | ---: |
| `clean` | 104 | 223 |
| `caution` | 159 | 73 |
| `poor` | 1 | 1 |
| `unusable` (`corrupt_signal`) | 36 | **3** |

- **Total recordings with changed tier or technical status:** **150 / 300** (complete per-row audit in `outputs/v3/p5_1/audio_300_changed_classifications.csv`).

| Old tier / status | New tier / status | Count |
| --- | --- | ---: |
| `caution` / `ok` | `clean` / `ok` | 107 |
| `unusable` / `corrupt_signal` | `caution` / `ok` | 20 |
| `unusable` / `corrupt_signal` | `clean` / `ok` | 16 |
| `clean` / `ok` | `caution` / `ok` | 4 |
| `caution` / `ok` | `unusable` / `corrupt_signal` | 3 |

### 1.2 Old vs New Across the 15 Clean 20-Second Controls

- **Previously falsely labeled `corrupt_signal`:** `4 / 15`
- **Newly labeled `corrupt_signal`:** **`0 / 15`**
- **Total changed clean controls:** `8 / 15` (full table in `outputs/v3/p5_1/clean_controls_15_comparison.csv`)

| Observation | Tier change | Verdict change | SNR (p95–p10) | Active dur (%) | Profile |
| --- | --- | --- | ---: | ---: | --- |
| `AUD:birdclef2024:asikoe2:XC417387` | `caution` → **`clean`** | `known_species` → **`known_species`** | 24.1 dB | 4.85 s (24.2%) | `active_signal` |
| `AUD:birdclef2024:blhori1:XC417133` | `unusable` → **`clean`** | `noise_or_artefact` → **`known_species`** | 15.1 dB | 1.55 s (15.1%) | `active_signal` |
| `AUD:birdclef2024:blhori1:XC594966` | `caution` → **`clean`** | `known_species` → **`known_species`** | 27.8 dB | 2.20 s (13.1%) | `active_signal` |
| `AUD:birdclef2024:brcful1:XC190735` | `caution` → **`clean`** | `known_species` → **`known_species`** | 40.7 dB | 3.85 s (19.2%) | `active_signal` |
| `AUD:birdclef2024:grejun2:XC206400` | `unusable` → **`clean`** | `noise_or_artefact` → **`ambiguous_insufficient_evidence`** | 25.2 dB | 2.65 s (13.2%) | `active_signal` |
| `AUD:birdclef2024:grejun2:XC209347` | `unusable` → **`clean`** | `noise_or_artefact` → **`ambiguous_insufficient_evidence`** | 12.7 dB | 3.05 s (15.2%) | `active_signal` |
| `AUD:birdclef2024:grejun2:XC398932` | `unusable` → **`caution`** | `noise_or_artefact` → **`ambiguous_insufficient_evidence`** | 27.6 dB | 1.55 s (7.8%) | `sparse_valid_signal` |
| `AUD:birdclef2024:grejun2:XC465728` | `caution` → **`clean`** | `ambiguous_insufficient_evidence` → **`ambiguous_insufficient_evidence`** | 37.8 dB | 7.05 s (44.1%) | `active_signal` |

### 1.3 Audio Recognition Stratified by Phase 5.1 Quality Tiers (`n = 100` eval rows)

Frozen operating point: `proto_margin @ 0.036451` (zero test tuning).

| Phase 5.1 tier | Total | Known | Unknown | Known closed Top-1 | Known FRR | Unknown rej (TPR) | Unknown acc (FPR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `caution` | 20 | 13 | 7 | 92.31% | 46.15% | 85.71% | 14.29% |
| `clean` | 78 | 36 | 42 | 91.67% | 16.67% | 100.00% | 0.00% |
| `unusable` | 2 | 1 | 1 | 0.00% | 100.00% | 100.00% | 0.00% |

### 1.4 Explanation of Material Differences

- All 36 recordings previously flagged `unusable` / `corrupt_signal` under absolute RMS `< 0.01` actually contained **`8.9–36.7 dB` of dynamic range** above their local noise floors and genuine acoustic events (quiet or sparse bird vocalisations): **20** moved to `caution / ok` and **16** moved to `clean / ok`.
- Conversely, **3** recordings previously left as `caution / ok` moved to `unusable / corrupt_signal` (`flat_noise_no_events`):
  - `AUD:birdclef2024:brnhao1:XC503417` (`val`): `snr=4.57 dB`, `peak_above_floor=4.65 dB`, `0.0 s` active
  - `AUD:birdclef2024:indpit1:XC572626` (`held_out_test`): `snr=3.98 dB`, `peak_above_floor=5.00 dB`, `0.0 s` active (high-frequency insect-band energy)
  - `AUD:birdclef2024:maghor2:XC754676` (`test`): `snr=3.44 dB`, `peak_above_floor=2.75 dB`, `0.0 s` active (low-frequency wind-band energy; **0/1 BirdNET Top-1**, **100% FRR**)
- Objective severe clipping (`>= 1%`, 1 real recording) takes precedence over `flat_noise_no_events` and remains flagged `poor` / `confirmed_artefact` → `noise_or_artefact`.
- Note: These 3 `flat_noise_no_events` recordings demonstrate genuine flat-envelope low-SNR recordings; unlike the Phase 5 absolute-RMS rule, they reflect absence of prominent acoustic events above the recording's own noise floor.

## 2. Workstream 2 — BioCLIP 2 Degradation Evaluation (COMPLETED on Colab Tesla T4)

- **Status:** **`completed_verified_colab_t4`** *(historical local-laptop blocker preserved unchanged in `outputs/v3/p5_1/bioclip2_degradation_blocker.json`)*
- **Environment:** Google Colab `Tesla T4` (`cuda`), `torch 2.14.1+cu130`, `open_clip_torch 4.3.0`, `timm 1.0.32`, `ultralytics 8.4.254`
- **Pinned models & checksums:**
  - BioCLIP 2: `imageomics/bioclip-2` @ `2957b322090f9cb17ae72c71981c7218a28d81e0`
  - MegaDetector V6: `MDV6-yolov9-c.pt` (`SHA-256: daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4`)
- **Geographic disclosure:** CCT20 represents **US California/Southwest camera-trap fauna — NOT Western Ghats biodiversity**.
- **Dataset counts & isolation:**
  - `480` manifest evaluation observations: **`240` `test` (known)** + **`240` `held_out_test` (unknown: `cat`, `raccoon`)**
  - **`394` detected observations** (`191` known + `203` unknown), **`86` detector misses** (`49` known + `37` unknown), **`0` download/decode errors**
  - **`0` reference-bank overlap** (independently verified against `outputs/v2/banks/image_species_bank.npz`)
  - **`5,122` total predictions:** `394` clean controls (`is_synthetic=False`) + `4,728` synthetic degraded copies (`is_synthetic=True`, strictly isolated in memory / `TemporaryDirectory`)
- **Runtime:** load `8.1s`, encode `308.9s`
- **Frozen thresholds (NO test-set tuning):** Phase 2 `val_q10` `top1_proto_sim = 0.85655`; Phase 3 `youden_loso` `nn_sim = 0.921625`
- **Verified Colab deliverables (byte-for-byte unchanged, 3/3 SHA-256 OK):**
  - `outputs/v3/p5_1/bioclip2_colab/bioclip2_degradation_predictions.csv`
  - `outputs/v3/p5_1/bioclip2_colab/bioclip2_degradation_metrics.json`
  - `outputs/v3/p5_1/bioclip2_colab/bioclip2_degradation_report.md`
  - `outputs/v3/p5_1/bioclip2_colab/bioclip2_degradation_SHA256.txt`

### 2.1 Results Across All 13 Conditions (Conditional vs End-to-End Top-1)

| Degradation | Level | `is_synthetic` | Top-1 (cond) | Top-5 (cond) | Top-1 (e2e incl. 49 misses) | P2 FRR | P2 Unk Rej (TPR) | P2 Unk Acc (FPR) | P3 FRR | P3 Unk Rej (TPR) | P3 Unk Acc (FPR) | P3 Abstain |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean_control` | `none` | `False` | 68.59% | 91.62% | 54.58% | 10.47% | 11.33% | 88.67% | 38.22% | 61.08% | 38.92% | 50.00% |
| `gaussian_blur` | `blur_r1` | `True` | 64.40% | 89.53% | 51.25% | 15.18% | 17.24% | 82.76% | 61.26% | 75.86% | 24.14% | 68.78% |
| `gaussian_blur` | `blur_r3` | `True` | 46.60% | 86.39% | 37.08% | 47.64% | 40.89% | 59.11% | 84.29% | 91.63% | 8.37% | 88.07% |
| `gaussian_blur` | `blur_r6` | `True` | 28.27% | 78.01% | 22.50% | 70.68% | 72.91% | 27.09% | 95.81% | 97.54% | 2.46% | 96.70% |
| `brightness_reduction` | `bright_50pct` | `True` | 63.87% | 92.15% | 50.83% | 8.90% | 10.84% | 89.16% | 41.36% | 62.07% | 37.93% | 52.03% |
| `brightness_reduction` | `bright_25pct` | `True` | 59.16% | 87.96% | 47.08% | 14.14% | 12.32% | 87.68% | 57.59% | 73.89% | 26.11% | 65.99% |
| `brightness_reduction` | `bright_10pct` | `True` | 40.84% | 76.96% | 32.50% | 36.65% | 33.00% | 67.00% | 86.39% | 94.58% | 5.42% | 90.61% |
| `synthetic_obstruction` | `obs_20pct` | `True` | 63.35% | 89.01% | 50.42% | 12.57% | 11.82% | 88.18% | 47.64% | 69.95% | 30.05% | 59.14% |
| `synthetic_obstruction` | `obs_40pct` | `True` | 55.50% | 85.86% | 44.17% | 19.90% | 18.72% | 81.28% | 66.49% | 80.79% | 19.21% | 73.86% |
| `synthetic_obstruction` | `obs_60pct` | `True` | 42.93% | 81.15% | 34.17% | 39.79% | 37.93% | 62.07% | 81.15% | 92.12% | 7.88% | 86.80% |
| `downsample_low_res` | `scale_0.5` | `True` | 63.87% | 91.10% | 50.83% | 14.14% | 12.32% | 87.68% | 53.93% | 69.95% | 30.05% | 62.18% |
| `downsample_low_res` | `scale_0.25` | `True` | 53.93% | 87.43% | 42.92% | 32.98% | 28.08% | 71.92% | 70.68% | 84.73% | 15.27% | 77.92% |
| `downsample_low_res` | `scale_0.125` | `True` | 36.13% | 83.77% | 28.75% | 57.59% | 53.20% | 46.80% | 90.05% | 93.60% | 6.40% | 91.88% |

### 2.2 Key Scientific Interpretation & Trade-Offs

- **Conditional vs end-to-end Top-1:** Evaluating only detected crops (`191/240`) overstates clean-control Top-1 by **`+14.01 pp`** (`68.59%` conditional vs `54.58%` end-to-end). All `86` detector misses (`49` known + `37` unknown) remain explicitly visible and are never silently dropped or misclassified as `noise_or_artefact`.
- **Degradation sensitivity:** Severe blur (`r=6`) causes the steepest recognition collapse (`68.59% → 28.27%` conditional; `22.50%` e2e), followed by downsampling (`0.125x`: `36.13%`), low brightness (`10%`: `40.84%`), and obstruction (`60%`: `42.93%`).
- **Known-species false-rejection trade-off:** Under the frozen Phase 3 threshold (`nn_sim @ 0.921625`), degradation drives safe abstention (`50.00% → 86.80%–96.70%`), suppressing unknown acceptance (`38.92% → 2.46%–7.88%`), **at the cost of high known-species false rejection (`38.22% → 81.15%–95.81%`)**. Conversely, Phase 2 `val_q10` (`proto_sim @ 0.85655`) keeps lower clean FRR (`10.47%`) but admits `88.67%` of clean unknowns as known.
- **No confirmed unknown-species discovery claim:** All unknown rejections denote observations *unknown to our reference bank* (`cat`/`raccoon` held-out US fauna), **not** confirmed new species.
- **Note on clean-control delta vs Phase 2.1:** Fresh in-memory cropping (`68.59%` cond Top-1) differs slightly (`-1.04 pp`) from Phase 2.1's JPEG-saved crops (`69.63%`) due to JPEG recompression absence and minor CUDA/Ultralytics boundary variation.
