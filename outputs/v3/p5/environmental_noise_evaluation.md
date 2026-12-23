# ARANYA Phase 5 — Environmental Noise Evaluation (Stop Condition Documented)

- **Generated (UTC):** `2026-12-23T20:09:01Z`
- **Status:** **STOPPED (Supervised Environmental-Noise Benchmark Not Executed)**

## 1. Why the Supervised Environmental-Noise Benchmark Was Stopped

Per the Phase 5 instructions:
> *"Use appropriately licensed environmental audio samples where available. Document dataset provenance and licences. Do not invent environmental classifications when evidence is insufficient. If suitable licensed environmental audio cannot be obtained, report the limitation and stop that specific experiment."*

Local inventory check confirmed:
- **No standalone licensed environmental-noise audio corpus** (such as ESC-50, UrbanSound8K, or FSD50K wind/rain/insect/speech clips) is present in this workspace.
- No external dataset downloads were executed in this offline/sandboxed phase, and no synthetic noise proxies were relabeled as real field recordings.

## 2. What Was Implemented & Measured Honestly

Measurable, reproducible acoustic **screening indicators** were implemented in `src/quality_v3/audio_quality.py` and run on all 300 real BirdCLEF 2024 recordings:

| Indicator | Frequency / Definition | Screening Threshold | Flagged (n / 300) | Validated Classifier? |
| --- | --- | --- | ---: | --- |
| Wind proxy | Energy ratio `< 300 Hz` | `>= 0.45` | 36 | No (`False`) |
| Speech-band concentration | Energy ratio `300–3400 Hz` | `>= 0.70` | 167 | No (`False`) |
| Insect-band concentration | Energy ratio `3–10 kHz` | `>= 0.45` | 82 | No (`False`) |
| Rain / broadband flatness | Spectral flatness `500–8000 Hz` | `>= 0.45` | 0 | No (`False`) |
| Clipping distortion | Fraction `|x| >= 0.99` | `>= 0.01` (artefact) | 1 | Objective waveform check |
| Silence / low signal | Fraction frames RMS `< 0.01` | `>= 0.90` (corrupt) | 36 | Objective waveform check |
| SNR proxy | `p95 - p10` frame dB | `< 6.0 dB` (caution) | 6 | Objective dynamic-range proxy |

## 3. Recommended Next Step (Outside Phase 5)

To validate wind, rain, insect, and human-speech precision/recall properly in a future phase:
1. Obtain a licensed standalone environmental-noise set (e.g., **ESC-50** CC BY-NC / **DEMAND** / **FSD50K** CC-licensed subsets, verifying license compatibility before committing).
2. Keep those clips strictly separate from BirdCLEF species banks and report per-class confusion matrices against real bird calls (especially checking overlap with 3–10 kHz birdsong and 300–3400 Hz calls).
