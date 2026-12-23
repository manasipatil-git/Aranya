# ARANYA Phase 5 — End-to-End Evaluation & Recognition by Quality Tier

- **Generated (UTC):** `2026-12-23T20:10:21Z`
- **Geographic disclosure:** CCT20 image dataset is **US California/Southwest camera-trap fauna — NOT Western Ghats**. BirdCLEF 2024 audio subset is Western Ghats recordings. Audio and image streams remain strictly independent.

## 1. Image End-to-End Metrics (No Hidden Detector Failures!)

### Detector Success Rate (`data/v2/image_manifest.csv`, `n = 1440`)

| Split | Total | Detected (`ok`) | Missed (`no_animal_detection`) | Detector success rate |
| --- | ---: | ---: | ---: | ---: |
| **Overall** | 1440 | 1187 | 253 | **82.43%** |
| `bank` | 720 | 591 | 129 | 82.08% |
| `val` | 240 | 202 | 38 | 84.17% |
| `test` (known) | 240 | 191 | 49 | 79.58% |
| `held_out_test` (unknown) | 240 | 203 | 37 | 84.58% |

### Recognition & Open-Set Metrics (Conditional vs End-to-End)

| Metric | Conditional on detection | End-to-end (incl. detector misses) |
| --- | ---: | ---: |
| Closed-set Top-1 accuracy (known test) | **69.63%** (`133/191`) | **55.42%** (`133/240`) |
| Phase 2 `val_q10` (`proto_sim @ 0.85655`) — Known false rejection / total abstention | 8.38% | **27.08%** (incl. 20.42% detector misses) |
| Phase 2 `val_q10` (`proto_sim @ 0.85655`) — Unknown rejection (TPR) / non-match-or-miss | 13.30% | 26.67% (accepted as known: 73.33%) |
| Phase 3 `youden_loso` (`nn_sim @ 0.921625`) — Known false rejection / total abstention | 37.17% | **50.00%** (incl. 20.42% detector misses) |
| Phase 3 `youden_loso` (`nn_sim @ 0.921625`) — Unknown rejection (TPR) / non-match-or-miss | 58.13% | 64.58% (accepted as known: 35.42%) |
| Phase 3 `youden_loso` — Selective correct (accepted & right / all 240 known test) | 76.67% | **38.33%** (`92/240`) |

> **Key honesty finding:** Evaluating only MegaDetector-successful crops overstates closed-set recognition by **+14.21 percentage points** (`69.63%` vs `55.42%`). All `253` `no_animal_detection` observations remain explicitly visible and map to `ambiguous_insufficient_evidence` (not `noise_or_artefact`).

## 2. Audio Recognition Stratified by Quality Tier (`n = 100` eval rows)

Operating point: frozen `proto_margin @ 0.036451`.

| Quality tier | Total | Known | Unknown | Known closed Top-1 | Known FRR | Unknown rej (TPR) | Unknown acc (FPR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `caution` | 49 | 23 | 26 | 82.61% | 30.43% | 96.15% | 3.85% |
| `clean` | 36 | 19 | 17 | 100.00% | 15.79% | 100.00% | 0.00% |
| `unusable` | 15 | 8 | 7 | 87.50% | 37.50% | 100.00% | 0.00% |
