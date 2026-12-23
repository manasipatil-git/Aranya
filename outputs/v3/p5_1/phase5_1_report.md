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

## 2. Workstream 2 — BioCLIP 2 Degradation Evaluation (Honest Blocker + Colab Runner Ready)

- **Status:** **`blocked_local_hardware_colab_script_prepared`**
- **Exact pinned BioCLIP 2 revision preserved:** `2957b322090f9cb17ae72c71981c7218a28d81e0`
- **Blocker:** Local machine has `1.16 GB` free RAM (`< 4.0 GB` required), no CUDA GPU, and lacks `open_clip_torch`, `timm`, and BioCLIP 2 weights.
- **Fabricated metrics?** **Zero.**
- **Deliverable prepared for Colab T4 execution:**
  - Script: `scripts/run_bioclip2_degradation_colab.py`
  - Guide: `docs/phase5_1_bioclip2_degradation_colab.md`
  - Blocker JSON: `outputs/v3/p5_1/bioclip2_degradation_blocker.json`
