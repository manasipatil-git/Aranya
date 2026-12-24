# ARANYA Phase 6 — Reproducibility & Operations Guide

## 1. Environment Requirements
- **OS:** Windows 11 (PowerShell 5.1) or Linux/Colab for GPU image inference
- **Python:** `3.13.4` (virtual environment `.venv`)
- **Hardware note:** Local audio/falsification/dashboard/tests run cleanly on CPU (`~1–1.5 GB` free RAM). Full BioCLIP 2 image inference requires `>= 4.0 GB` free RAM or a CUDA GPU (Google Colab Tesla T4 used for Phases 2.1 & 5.1).

## 2. Installation
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Optional GPU/Colab packages (`open_clip_torch`, `timm`, `ultralytics`) are documented in [phase2_1_image_bank_setup.md](phase2_1_image_bank_setup.md) and [phase5_1_bioclip2_degradation_colab.md](phase5_1_bioclip2_degradation_colab.md).

## 3. Pinned Model Revisions & Configuration
| Component | Model / Artifact | Revision / SHA-256 | Notes |
| --- | --- | --- | --- |
| Audio predictions & embeddings | `BirdNET-v2.4-fp16-litert-fallback` | `is_perch=False` (`1024`-dim) | Cached under `models_cache/birdnet/` |
| Camera-trap detector | `MDV6-yolov9-c.pt` | `daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4` | `conf=0.20`, `imgsz=1280` |
| Image embeddings | `imageomics/bioclip-2` | `2957b322090f9cb17ae72c71981c7218a28d81e0` (`768`-dim) | Run on Colab Tesla T4 |
| Audio open-set threshold (frozen) | `proto_margin` | `0.036451` | From `outputs/v2/open_set/calibration_thresholds.json` |
| Image open-set thresholds (frozen) | `top1_proto_sim` (P2) / `nn_sim` (P3) | `0.85655` / `0.921625` | Never tuned on test set |

## 4. Exact Verified Commands (Phases 1–6)
```powershell
# Phase 1 / 1.1 verification (read-only)
.\.venv\Scripts\python.exe scripts/verify_audio_outputs.py
.\.venv\Scripts\python.exe scripts/verify_image_outputs.py --metadata-only
.\.venv\Scripts\python.exe scripts/verify_image_embeddings.py --metadata-only

# Phase 5 & 5.1 quality pipelines
.\.venv\Scripts\python.exe scripts/run_phase5_quality.py
.\.venv\Scripts\python.exe scripts/run_phase5_1_audio_activity.py

# Phase 6 integration stages (outputs strictly under outputs/v3/p6/)
.\.venv\Scripts\python.exe scripts/run_phase6_stage1.py
.\.venv\Scripts\python.exe scripts/run_phase6_integration.py
.\.venv\Scripts\python.exe scripts/run_phase6_linkage.py
.\.venv\Scripts\python.exe scripts/run_phase6_final_audit.py

# Full regression & scientific integrity test suite
.\.venv\Scripts\python.exe -m pytest -q

# Launch read-only evidence dashboard locally
.\.venv\Scripts\streamlit.exe run src/dashboard/app.py
```

## 5. Key Input & Output Locations
- **Protected inputs:** `outputs/audio/`, `outputs/images/`, `outputs/falsification/`, `outputs/v2/`, `outputs/v3/p4/`, `outputs/v3/p5/`, `outputs/v3/p5_1/`, `data/v2/`
- **Phase 6 outputs:**
  - `outputs/v3/p6/stage1/` — Stage 1 integration ledger (`216` downgrade audit rows)
  - `outputs/v3/p6/stage2/` — Authoritative deterministic verdicts (`596` records, `216` changed, `596` queue rows, `11` input SHA-256 hashes)
  - `outputs/v3/p6/stage3/` — Real-data linkage audit (`0` cross-modal links, `independent: 1`)
  - `outputs/v3/p6/final_audit/` — Stage 5 traceability, determinism, and scientific integrity audit

## 6. Expected Output Counts (Verified)
- **Audio observations (`100`):** `38` `known_species`, `60` `ambiguous_insufficient_evidence`, `2` `noise_or_artefact`, `0` `candidate_biological_pattern`
- **Image observations (`480` = `394` detected + `86` misses):** `0` `known_species`, `480` `ambiguous_insufficient_evidence`, `0` `noise_or_artefact`, `0` `candidate_biological_pattern`
- **Clusters (`16` = `3` audio + `13` image):** `0` `known_species`, `16` `ambiguous_insufficient_evidence`, `0` `candidate_biological_pattern`
- **Investigation queue:** `596` (`critical: 6`, `high: 72`, `medium: 478`, `low: 40`)
- **Cross-modal links:** `0`

## 7. Checksum Manifests
- `backups/person1_audio_completed/MANIFEST_SHA256.txt` (`22 OK, 0 BAD`)
- `backups/baseline_v1/MANIFEST_SHA256.txt` (`87 OK, 0 BAD`, untracked local backup)
- `outputs/v2/image_bank_colab_SHA256.txt` (`7 OK, 0 BAD`)
- `outputs/v3/p5_1/bioclip2_colab/bioclip2_degradation_SHA256.txt` (`3 OK, 0 BAD`)

## 8. Troubleshooting
- **Image verification fails on fresh clone:** Pass `--metadata-only`; raw CCT20 media is excluded from Git by design.
- **BioCLIP 2 local OOM / RAM error:** Use Google Colab Tesla T4 via [phase5_1_bioclip2_degradation_colab.md](phase5_1_bioclip2_degradation_colab.md).
- **Dashboard missing Phase 6 files:** Section 10 displays a clean warning naming missing files and never fabricates data.
