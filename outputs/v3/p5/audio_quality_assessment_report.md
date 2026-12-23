# ARANYA Phase 5 — Audio Quality Assessment Report

- **Generated (UTC):** `2026-12-23T20:09:01Z`
- **Source manifest:** `data/v2/audio_manifest.csv` (300 real BirdCLEF 2024 recordings; Western Ghats subset)
- **Readable files:** 300 / 300
- **Environmental noise classification validated?** `False` — spectral indicators below are **screening proxies only** (no standalone labeled environmental-noise dataset available locally).
- **Protected outputs modified?** None.

## 1. Quality Tier & Technical Status Distribution

| Quality tier | Count | Share |
| --- | ---: | ---: |
| `caution` | 159 | 53.0% |
| `clean` | 104 | 34.7% |
| `poor` | 1 | 0.3% |
| `unusable` | 36 | 12.0% |

| Technical status | Count | Share |
| --- | ---: | ---: |
| `confirmed_artefact` | 1 | 0.3% |
| `corrupt_signal` | 36 | 12.0% |
| `ok` | 263 | 87.7% |

## 2. Continuous Acoustic Metric Summary

| Metric | Min | Median | Mean | Max |
| --- | ---: | ---: | ---: | ---: |
| `duration_sec` | 2.81 | 23.51 | 36.11 | 292.75 |
| `snr_proxy_db` (p95 - p10 frame dB) | 3.44 | 21.59 | 22.12 | 79.79 |
| `rms_db` | -64.24 | -29.41 | -30.98 | -9.03 |
| `clipping_ratio` | 0.000000 | 0.000000 | 0.000150 | 0.027633 |
| `silence_ratio` | 0.0000 | 0.5323 | 0.4777 | 1.0000 |
| `wind_energy_ratio` (<300 Hz) | 0.0000 | 0.0140 | 0.1334 | 0.9972 |
| `speech_band_ratio` (300–3400 Hz) | 0.0008 | 0.7695 | 0.6215 | 1.0000 |
| `insect_band_ratio` (3–10 kHz) | 0.0001 | 0.1555 | 0.2978 | 0.9999 |
| `rain_flatness_proxy` (0.5–8 kHz) | 0.0000 | 0.0485 | 0.0780 | 0.4147 |

## 3. Screening Flag Prevalence (Descriptive Only)

| Flag | Count | Share |
| --- | ---: | ---: |
| `speech_band_concentration_proxy` | 167 | 55.7% |
| `high_silence` | 121 | 40.3% |
| `insect_proxy_high_freq_energy` | 82 | 27.3% |
| `wind_proxy_low_freq_energy` | 36 | 12.0% |
| `mostly_silent_signal` | 36 | 12.0% |
| `low_peak_level` | 22 | 7.3% |
| `short_clip_lt_5s` | 9 | 3.0% |
| `low_snr_proxy` | 6 | 2.0% |
| `minor_clipping` | 3 | 1.0% |
| `severe_clipping_distortion` | 1 | 0.3% |

## 4. Audio Source Licenses (From `data/v2/audio_manifest.csv`)

| License | Recordings |
| --- | ---: |
| Creative Commons Attribution-NonCommercial-ShareAlike 4.0 | 261 |
| Creative Commons Attribution-NonCommercial-ShareAlike 3.0 | 24 |
| Creative Commons Attribution-ShareAlike 4.0 | 14 |
| Creative Commons Attribution-ShareAlike 3.0 | 1 |

## 5. Scientific Safeguard Note

- A high `insect_band_ratio` (3–10 kHz) or `speech_band_ratio` (300–3400 Hz) **frequently overlaps real bird vocalisations** and is NOT proof of insect or human contamination.
- Recordings flagged `confirmed_artefact` reflect **objective waveform clipping (`>= 1%` samples at `|x| >= 0.99`)**; recordings flagged `corrupt_signal` reflect objective silence (`>= 90%`) or duration `< 1.0 s`.
- Poor-quality biological observations are gated to `ambiguous_insufficient_evidence` rather than automatically called `noise_or_artefact`.
- **Important honest finding (`silence_ratio >= 0.90`):** Real BirdCLEF field recordings can contain sparse bird vocalisations against very quiet backgrounds (`frame_rms < 0.01`). As a result, 36/300 recordings (`12.0%`) triggered `corrupt_signal`/`unusable`, yet the 8 known-test recordings in that group still reached **87.50% BirdNET Top-1 accuracy** (see `recognition_by_quality.md`). Future work should replace global RMS silence gating with peak/SNR-relative activity detection before discarding quiet field recordings.
