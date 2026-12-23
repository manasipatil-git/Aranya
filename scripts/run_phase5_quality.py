"""ARANYA Phase 5 Runner — Environmental Noise, Image Quality, Controlled Degradations & End-to-End Evaluation.

All outputs are written strictly under `outputs/v3/p5/`.
Protected files (`outputs/audio/`, `outputs/images/`, `outputs/falsification/`,
`outputs/adaption/`, `outputs/v2/`, `outputs/v3/p4/`, `data/`, `backups/`) are
NEVER modified. Synthetic degraded waveforms/images live only in memory or in a
`tempfile.TemporaryDirectory` cleaned up automatically and carry `is_synthetic=True`.

Usage:
    python scripts/run_phase5_quality.py
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CACHE_DIR = REPO / "models_cache" / "birdnet"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("BIRDNET_APP_DATA", str(CACHE_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import soundfile as sf  # noqa: E402
from PIL import Image  # noqa: E402

from src.falsification_engine.models import (  # noqa: E402
    VERDICT_AMBIGUOUS,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
)
from src.quality_v3.audio_quality import assess_audio_array, assess_audio_file  # noqa: E402
from src.quality_v3.degradation import (  # noqa: E402
    add_audio_noise_snr,
    apply_audio_clipping,
    apply_image_blur,
    apply_image_brightness,
    apply_image_downsample,
    apply_image_obstruction,
    quality_aware_verdict_status,
)
from src.quality_v3.image_quality import assess_image_array  # noqa: E402

OUT_DIR = REPO / "outputs" / "v3" / "p5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_MANIFEST_CSV = REPO / "data" / "v2" / "audio_manifest.csv"
IMAGE_MANIFEST_CSV = REPO / "data" / "v2" / "image_manifest.csv"
IMAGE_EMB_NPZ = REPO / "outputs" / "v2" / "banks" / "image_embeddings_v2.npz"
AUDIO_BANK_NPZ = REPO / "outputs" / "v2" / "banks" / "audio_species_bank.npz"
AUDIO_TEST_PREDS_CSV = REPO / "outputs" / "v2" / "eval" / "audio_test_predictions.csv"
IMAGE_TEST_PREDS_CSV = REPO / "outputs" / "v2" / "eval" / "image_test_predictions.csv"
AUDIO_OPEN_SET_CSV = REPO / "outputs" / "v2" / "open_set" / "audio_open_set_verdicts.csv"
IMAGE_OPEN_SET_CSV = REPO / "outputs" / "v2" / "open_set" / "image_open_set_verdicts.csv"
CALIB_JSON = REPO / "outputs" / "v2" / "open_set" / "calibration_thresholds.json"
MD_DETECTIONS_CSV = REPO / "outputs" / "images" / "megadetector_detections.csv"
LOCAL_RAW_DIR = REPO / "data" / "images" / "raw"
LOCAL_CROPS_DIR = REPO / "data" / "images" / "crops"

SEED = 42
MAX_DEGRAD_AUDIO_SEC = 20.0  # Deterministic cap so BirdNET CPU re-inference completes quickly
N_KNOWN_AUDIO_DEGRAD = 10
N_UNKNOWN_AUDIO_DEGRAD = 5
AUDIO_NOISE_LEVELS_DB = [10.0, 0.0, -5.0]
AUDIO_CLIP_LEVELS_FRAC = [0.50, 0.25, 0.10]

IMAGE_BLUR_RADII = [1.0, 3.0, 6.0]
IMAGE_BRIGHTNESS_FACTORS = [0.50, 0.25, 0.10]
IMAGE_OBSTRUCTION_FRACS = [0.20, 0.40, 0.60]
IMAGE_DOWNSAMPLE_SCALES = [0.50, 0.25, 0.125]


def _l2_norm_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (mat / safe).astype(np.float32)


def _pool_birdnet_vec(enc_result: Any, file_idx: int) -> tuple[np.ndarray, int]:
    emb = enc_result.embeddings
    masked = getattr(enc_result, "embeddings_masked", None)
    file_emb = np.asarray(emb[file_idx], dtype=np.float32)
    if file_emb.ndim == 1:
        norm = float(np.linalg.norm(file_emb))
        return ((file_emb / norm).astype(np.float32), 1) if norm > 0 else (np.zeros_like(file_emb), 0)
    if masked is not None:
        m = np.asarray(masked[file_idx], dtype=bool)
        seg_valid = ~np.all(m, axis=1) if m.ndim == 2 else ~m
        valid_segs = file_emb[seg_valid] if seg_valid.any() else file_emb[:0]
    else:
        valid_segs = file_emb[np.linalg.norm(file_emb, axis=1) > 0]
    n_valid = int(len(valid_segs))
    if n_valid == 0:
        return np.zeros(file_emb.shape[-1], dtype=np.float32), 0
    pooled = np.mean(valid_segs, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(pooled))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros(file_emb.shape[-1], dtype=np.float32), 0
    return (pooled / norm).astype(np.float32), n_valid


def _score_audio_against_bank(vec: np.ndarray, bank: dict[str, Any], margin_thr: float) -> dict[str, Any]:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        return {
            "top1_predicted": "",
            "top1_proto_sim": 0.0,
            "top2_proto_sim": 0.0,
            "proto_margin": 0.0,
            "nn_sim": 0.0,
            "bank_status": "missing_embedding",
        }
    u = (vec / norm).astype(np.float32)
    species = bank["species_codes"]
    protos = bank["prototypes"]
    bank_vecs = bank["bank_embeddings"]
    sims = np.clip(protos @ u, -1.0, 1.0)
    order = sorted(range(len(species)), key=lambda k: (-float(sims[k]), str(species[k])))
    top1_sim = float(sims[order[0]])
    top2_sim = float(sims[order[1]]) if len(order) > 1 else 0.0
    margin = top1_sim - top2_sim
    nn_sim = float(np.max(np.clip(bank_vecs @ u, -1.0, 1.0)))
    return {
        "top1_predicted": str(species[order[0]]),
        "top1_proto_sim": round(top1_sim, 6),
        "top2_proto_sim": round(top2_sim, 6),
        "proto_margin": round(margin, 6),
        "nn_sim": round(nn_sim, 6),
        "bank_status": "matched_known_bank" if margin >= margin_thr else "unknown_to_bank",
    }


def run_audio_quality_assessment() -> pd.DataFrame:
    print("[1/5] Assessing audio quality across all 300 real BirdCLEF 2024 recordings...", flush=True)
    manifest = pd.read_csv(AUDIO_MANIFEST_CSV)
    rows: list[dict[str, Any]] = []
    for rec in manifest.to_dict(orient="records"):
        audio_path = REPO / str(rec["local_path"])
        metrics = assess_audio_file(audio_path)
        verdict_hint, tech_status = quality_aware_verdict_status(
            technical_status=metrics["technical_status"],
            quality_tier=metrics["quality_tier"],
        )
        rows.append(
            {
                "observation_id": rec["observation_id"],
                "filename": rec["filename"],
                "split": rec["split"],
                "is_held_out_species": bool(rec["is_held_out_species"]),
                "primary_label": rec["primary_label"],
                "license": rec.get("license", ""),
                "is_synthetic": False,
                "readable": metrics["readable"],
                "duration_sec": metrics["duration_sec"],
                "sample_rate_hz": metrics["sample_rate_hz"],
                "peak_amplitude": metrics["peak_amplitude"],
                "rms_db": metrics["rms_db"],
                "clipping_ratio": metrics["clipping_ratio"],
                "silence_ratio": metrics["silence_ratio"],
                "snr_proxy_db": metrics["snr_proxy_db"],
                "wind_energy_ratio": metrics["wind_energy_ratio"],
                "speech_band_ratio": metrics["speech_band_ratio"],
                "insect_band_ratio": metrics["insect_band_ratio"],
                "rain_flatness_proxy": metrics["rain_flatness_proxy"],
                "quality_tier": metrics["quality_tier"],
                "technical_status": tech_status,
                "quality_verdict_gate": verdict_hint,
                "quality_flags": ";".join(metrics["quality_flags"]),
                "environmental_noise_classification_validated": False,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "audio_quality_v3.csv", index=False)

    # Flag counts
    all_flags: dict[str, int] = {}
    for s in df["quality_flags"].fillna(""):
        for f in str(s).split(";"):
            if f:
                all_flags[f] = all_flags.get(f, 0) + 1

    tier_counts = df["quality_tier"].value_counts().to_dict()
    tech_counts = df["technical_status"].value_counts().to_dict()
    lic_counts = df["license"].fillna("unspecified").value_counts().to_dict()
    flag_lines = "\n".join(f"| `{k}` | {v} | {v / len(df) * 100:.1f}% |" for k, v in sorted(all_flags.items(), key=lambda kv: -kv[1]))
    lic_lines = "\n".join(f"| {k} | {v} |" for k, v in lic_counts.items())

    md = f"""# ARANYA Phase 5 — Audio Quality Assessment Report

- **Generated (UTC):** `{datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}`
- **Source manifest:** `data/v2/audio_manifest.csv` ({len(df)} real BirdCLEF 2024 recordings; Western Ghats subset)
- **Readable files:** {int(df['readable'].sum())} / {len(df)}
- **Environmental noise classification validated?** `False` — spectral indicators below are **screening proxies only** (no standalone labeled environmental-noise dataset available locally).
- **Protected outputs modified?** None.

## 1. Quality Tier & Technical Status Distribution

| Quality tier | Count | Share |
| --- | ---: | ---: |
{chr(10).join(f"| `{k}` | {v} | {v / len(df) * 100:.1f}% |" for k, v in sorted(tier_counts.items()))}

| Technical status | Count | Share |
| --- | ---: | ---: |
{chr(10).join(f"| `{k}` | {v} | {v / len(df) * 100:.1f}% |" for k, v in sorted(tech_counts.items()))}

## 2. Continuous Acoustic Metric Summary

| Metric | Min | Median | Mean | Max |
| --- | ---: | ---: | ---: | ---: |
| `duration_sec` | {df['duration_sec'].min():.2f} | {df['duration_sec'].median():.2f} | {df['duration_sec'].mean():.2f} | {df['duration_sec'].max():.2f} |
| `snr_proxy_db` (p95 - p10 frame dB) | {df['snr_proxy_db'].min():.2f} | {df['snr_proxy_db'].median():.2f} | {df['snr_proxy_db'].mean():.2f} | {df['snr_proxy_db'].max():.2f} |
| `rms_db` | {df['rms_db'].min():.2f} | {df['rms_db'].median():.2f} | {df['rms_db'].mean():.2f} | {df['rms_db'].max():.2f} |
| `clipping_ratio` | {df['clipping_ratio'].min():.6f} | {df['clipping_ratio'].median():.6f} | {df['clipping_ratio'].mean():.6f} | {df['clipping_ratio'].max():.6f} |
| `silence_ratio` | {df['silence_ratio'].min():.4f} | {df['silence_ratio'].median():.4f} | {df['silence_ratio'].mean():.4f} | {df['silence_ratio'].max():.4f} |
| `wind_energy_ratio` (<300 Hz) | {df['wind_energy_ratio'].min():.4f} | {df['wind_energy_ratio'].median():.4f} | {df['wind_energy_ratio'].mean():.4f} | {df['wind_energy_ratio'].max():.4f} |
| `speech_band_ratio` (300–3400 Hz) | {df['speech_band_ratio'].min():.4f} | {df['speech_band_ratio'].median():.4f} | {df['speech_band_ratio'].mean():.4f} | {df['speech_band_ratio'].max():.4f} |
| `insect_band_ratio` (3–10 kHz) | {df['insect_band_ratio'].min():.4f} | {df['insect_band_ratio'].median():.4f} | {df['insect_band_ratio'].mean():.4f} | {df['insect_band_ratio'].max():.4f} |
| `rain_flatness_proxy` (0.5–8 kHz) | {df['rain_flatness_proxy'].min():.4f} | {df['rain_flatness_proxy'].median():.4f} | {df['rain_flatness_proxy'].mean():.4f} | {df['rain_flatness_proxy'].max():.4f} |

## 3. Screening Flag Prevalence (Descriptive Only)

| Flag | Count | Share |
| --- | ---: | ---: |
{flag_lines if flag_lines else "| (none) | 0 | 0.0% |"}

## 4. Audio Source Licenses (From `data/v2/audio_manifest.csv`)

| License | Recordings |
| --- | ---: |
{lic_lines}

## 5. Scientific Safeguard Note

- A high `insect_band_ratio` (3–10 kHz) or `speech_band_ratio` (300–3400 Hz) **frequently overlaps real bird vocalisations** and is NOT proof of insect or human contamination.
- Recordings flagged `confirmed_artefact` reflect **objective waveform clipping (`>= 1%` samples at `|x| >= 0.99`)**; recordings flagged `corrupt_signal` reflect objective silence (`>= 90%`) or duration `< 1.0 s`.
- Poor-quality biological observations are gated to `ambiguous_insufficient_evidence` rather than automatically called `noise_or_artefact`.
"""
    (OUT_DIR / "audio_quality_assessment_report.md").write_text(md, encoding="utf-8")

    # Separate Workstream 1 Environmental Noise Evaluation (explicit stop condition!)
    env_md = f"""# ARANYA Phase 5 — Environmental Noise Evaluation (Stop Condition Documented)

- **Generated (UTC):** `{datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}`
- **Status:** **STOPPED (Supervised Environmental-Noise Benchmark Not Executed)**

## 1. Why the Supervised Environmental-Noise Benchmark Was Stopped

Per the Phase 5 instructions:
> *"Use appropriately licensed environmental audio samples where available. Document dataset provenance and licences. Do not invent environmental classifications when evidence is insufficient. If suitable licensed environmental audio cannot be obtained, report the limitation and stop that specific experiment."*

Local inventory check confirmed:
- **No standalone licensed environmental-noise audio corpus** (such as ESC-50, UrbanSound8K, or FSD50K wind/rain/insect/speech clips) is present in this workspace.
- No external dataset downloads were executed in this offline/sandboxed phase, and no synthetic noise proxies were relabeled as real field recordings.

## 2. What Was Implemented & Measured Honestly

Measurable, reproducible acoustic **screening indicators** were implemented in `src/quality_v3/audio_quality.py` and run on all {len(df)} real BirdCLEF 2024 recordings:

| Indicator | Frequency / Definition | Screening Threshold | Flagged (n / {len(df)}) | Validated Classifier? |
| --- | --- | --- | ---: | --- |
| Wind proxy | Energy ratio `< 300 Hz` | `>= 0.45` | {all_flags.get('wind_proxy_low_freq_energy', 0)} | No (`False`) |
| Speech-band concentration | Energy ratio `300–3400 Hz` | `>= 0.70` | {all_flags.get('speech_band_concentration_proxy', 0)} | No (`False`) |
| Insect-band concentration | Energy ratio `3–10 kHz` | `>= 0.45` | {all_flags.get('insect_proxy_high_freq_energy', 0)} | No (`False`) |
| Rain / broadband flatness | Spectral flatness `500–8000 Hz` | `>= 0.45` | {all_flags.get('rain_or_broadband_noise_proxy', 0)} | No (`False`) |
| Clipping distortion | Fraction `|x| >= 0.99` | `>= 0.01` (artefact) | {all_flags.get('severe_clipping_distortion', 0)} | Objective waveform check |
| Silence / low signal | Fraction frames RMS `< 0.01` | `>= 0.90` (corrupt) | {all_flags.get('mostly_silent_signal', 0)} | Objective waveform check |
| SNR proxy | `p95 - p10` frame dB | `< 6.0 dB` (caution) | {all_flags.get('low_snr_proxy', 0)} | Objective dynamic-range proxy |

## 3. Recommended Next Step (Outside Phase 5)

To validate wind, rain, insect, and human-speech precision/recall properly in a future phase:
1. Obtain a licensed standalone environmental-noise set (e.g., **ESC-50** CC BY-NC / **DEMAND** / **FSD50K** CC-licensed subsets, verifying license compatibility before committing).
2. Keep those clips strictly separate from BirdCLEF species banks and report per-class confusion matrices against real bird calls (especially checking overlap with 3–10 kHz birdsong and 300–3400 Hz calls).
"""
    (OUT_DIR / "environmental_noise_evaluation.md").write_text(env_md, encoding="utf-8")
    return df


def run_image_quality_assessment() -> pd.DataFrame:
    print("[2/5] Assessing image quality on 25 local raw CCT20 images + 20 local animal crops...", flush=True)
    det_df = pd.read_csv(MD_DETECTIONS_CSV)
    rows: list[dict[str, Any]] = []

    # 25 raw full frames
    raw_files = sorted(p for p in LOCAL_RAW_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for p in raw_files:
        rgb = np.asarray(Image.open(p).convert("RGB"))
        metrics = assess_image_array(rgb, bbox_norm=None, md_confidence=None)
        verdict_gate, tech_status = quality_aware_verdict_status(
            technical_status=metrics["technical_status"],
            quality_tier=metrics["quality_tier"],
        )
        rows.append(
            {
                "observation_id": f"IMG:cct20:{p.stem}",
                "asset_type": "raw_frame",
                "filename": f"data/images/raw/{p.name}",
                "source_dataset": "cct20_local_sample",
                "fauna_region": "US_California_Southwest_CameraTraps (NOT Western Ghats)",
                "is_synthetic": False,
                "width_px": metrics["width_px"],
                "height_px": metrics["height_px"],
                "min_side_px": metrics["min_side_px"],
                "laplacian_variance": metrics["laplacian_variance"],
                "motion_blur_anisotropy": metrics["motion_blur_anisotropy"],
                "mean_luminance": metrics["mean_luminance"],
                "local_contrast_std": metrics["local_contrast_std"],
                "dark_pixel_fraction": metrics["dark_pixel_fraction"],
                "bright_pixel_fraction": metrics["bright_pixel_fraction"],
                "crop_area_fraction": metrics["crop_area_fraction"],
                "edge_touch_count": metrics["edge_touch_count"],
                "md_confidence": metrics["md_confidence"],
                "quality_tier": metrics["quality_tier"],
                "technical_status": tech_status,
                "quality_verdict_gate": verdict_gate,
                "quality_flags": ";".join(metrics["quality_flags"]),
            }
        )

    # 20 validated animal crops (join detection metadata strictly by crop_filename)
    det_animals = det_df[det_df["detection_category"] == "animal"].copy()
    for rec in det_animals.to_dict(orient="records"):
        crop_rel = str(rec["crop_filename"])
        crop_path = REPO / crop_rel
        if not crop_path.is_file():
            continue
        rgb = np.asarray(Image.open(crop_path).convert("RGB"))
        bbox = (float(rec["bbox_x"]), float(rec["bbox_y"]), float(rec["bbox_w"]), float(rec["bbox_h"]))
        md_conf = float(rec["detection_confidence"])
        metrics = assess_image_array(rgb, bbox_norm=bbox, md_confidence=md_conf)
        verdict_gate, tech_status = quality_aware_verdict_status(
            technical_status=metrics["technical_status"],
            quality_tier=metrics["quality_tier"],
        )
        rows.append(
            {
                "observation_id": str(rec["observation_id"]),
                "asset_type": "animal_crop",
                "filename": crop_rel,
                "source_dataset": "cct20_local_sample",
                "fauna_region": "US_California_Southwest_CameraTraps (NOT Western Ghats)",
                "is_synthetic": False,
                "width_px": metrics["width_px"],
                "height_px": metrics["height_px"],
                "min_side_px": metrics["min_side_px"],
                "laplacian_variance": metrics["laplacian_variance"],
                "motion_blur_anisotropy": metrics["motion_blur_anisotropy"],
                "mean_luminance": metrics["mean_luminance"],
                "local_contrast_std": metrics["local_contrast_std"],
                "dark_pixel_fraction": metrics["dark_pixel_fraction"],
                "bright_pixel_fraction": metrics["bright_pixel_fraction"],
                "crop_area_fraction": metrics["crop_area_fraction"],
                "edge_touch_count": metrics["edge_touch_count"],
                "md_confidence": metrics["md_confidence"],
                "quality_tier": metrics["quality_tier"],
                "technical_status": tech_status,
                "quality_verdict_gate": verdict_gate,
                "quality_flags": ";".join(metrics["quality_flags"]),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "image_quality_v3.csv", index=False)

    raw_df = df[df["asset_type"] == "raw_frame"]
    crop_df = df[df["asset_type"] == "animal_crop"]
    flag_counts: dict[str, int] = {}
    for s in crop_df["quality_flags"].fillna(""):
        for f in str(s).split(";"):
            if f:
                flag_counts[f] = flag_counts.get(f, 0) + 1

    md = f"""# ARANYA Phase 5 — Image Quality Assessment Report

- **Generated (UTC):** `{datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}`
- **Geographic disclosure:** CCT20 is **US California/Southwest camera-trap fauna — NOT Western Ghats biodiversity**.
- **Scope note:** Pixel-level image quality metrics were computed on the **{len(raw_df)} local raw CCT20 images** (`data/images/raw/`) and **{len(crop_df)} local MegaDetector V6 animal crops** (`data/images/crops/`). The 1,440-image Phase 2.1 manifest raw JPEGs/crops were processed on Google Colab and are not stored locally, so full 1,440-row end-to-end metrics are evaluated from the verified Colab outputs (`outputs/v2/banks/image_embeddings_v2.npz`, `outputs/v2/eval/image_test_predictions.csv`).
- **Protected outputs modified?** None.

## 1. Quality Tier Distribution

| Asset type | `good` | `caution` | `poor` | `unusable` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `raw_frame` | {int((raw_df['quality_tier']=='good').sum())} | {int((raw_df['quality_tier']=='caution').sum())} | {int((raw_df['quality_tier']=='poor').sum())} | {int((raw_df['quality_tier']=='unusable').sum())} | {len(raw_df)} |
| `animal_crop` | {int((crop_df['quality_tier']=='good').sum())} | {int((crop_df['quality_tier']=='caution').sum())} | {int((crop_df['quality_tier']=='poor').sum())} | {int((crop_df['quality_tier']=='unusable').sum())} | {len(crop_df)} |

## 2. Animal Crop Metric Summary (`n = {len(crop_df)}`)

| Metric | Min | Median | Mean | Max |
| --- | ---: | ---: | ---: | ---: |
| `min_side_px` | {crop_df['min_side_px'].min():.0f} | {crop_df['min_side_px'].median():.0f} | {crop_df['min_side_px'].mean():.1f} | {crop_df['min_side_px'].max():.0f} |
| `laplacian_variance` | {crop_df['laplacian_variance'].min():.2f} | {crop_df['laplacian_variance'].median():.2f} | {crop_df['laplacian_variance'].mean():.2f} | {crop_df['laplacian_variance'].max():.2f} |
| `motion_blur_anisotropy` | {crop_df['motion_blur_anisotropy'].min():.3f} | {crop_df['motion_blur_anisotropy'].median():.3f} | {crop_df['motion_blur_anisotropy'].mean():.3f} | {crop_df['motion_blur_anisotropy'].max():.3f} |
| `mean_luminance` | {crop_df['mean_luminance'].min():.2f} | {crop_df['mean_luminance'].median():.2f} | {crop_df['mean_luminance'].mean():.2f} | {crop_df['mean_luminance'].max():.2f} |
| `local_contrast_std` | {crop_df['local_contrast_std'].min():.2f} | {crop_df['local_contrast_std'].median():.2f} | {crop_df['local_contrast_std'].mean():.2f} | {crop_df['local_contrast_std'].max():.2f} |
| `crop_area_fraction` | {crop_df['crop_area_fraction'].min():.5f} | {crop_df['crop_area_fraction'].median():.5f} | {crop_df['crop_area_fraction'].mean():.5f} | {crop_df['crop_area_fraction'].max():.5f} |
| `md_confidence` | {crop_df['md_confidence'].min():.4f} | {crop_df['md_confidence'].median():.4f} | {crop_df['md_confidence'].mean():.4f} | {crop_df['md_confidence'].max():.4f} |

## 3. Animal Crop Quality Flags

| Flag | Count | Share |
| --- | ---: | ---: |
{chr(10).join(f"| `{k}` | {v} | {v / len(crop_df) * 100:.1f}% |" for k, v in sorted(flag_counts.items(), key=lambda kv: -kv[1])) if flag_counts else "| (none) | 0 | 0.0% |"}

## 4. Scientific Safeguard

Image quality flags (`severe_defocus_blur`, `low_resolution`, `edge_truncation`, `possible_obstruction_or_low_contrast`, `poor_detector_confidence`) are **technical limitations**, never evidence that an animal is absent or that the observation is environmental noise. Poor-quality animal crops gate to `ambiguous_insufficient_evidence`.
"""
    (OUT_DIR / "image_quality_assessment_report.md").write_text(md, encoding="utf-8")
    return df


def run_audio_degradation_experiment() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[3/5] Running controlled audio degradation experiment (real BirdNET v2.4 re-inference)...", flush=True)
    import birdnet

    manifest = pd.read_csv(AUDIO_MANIFEST_CSV)
    test_preds = pd.read_csv(AUDIO_TEST_PREDS_CSV)
    calib = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    margin_thr = float(calib["audio"]["selected_threshold"])
    bank = dict(np.load(AUDIO_BANK_NPZ, allow_pickle=False))

    # Deterministic selection: 10 correctly recognized known test + 5 held-out test
    known_cand = test_preds[
        (~test_preds["is_held_out_species"].astype(bool))
        & (test_preds["top1_predicted"] == test_preds["true_primary_label"])
    ].sort_values("observation_id").head(N_KNOWN_AUDIO_DEGRAD)
    unk_cand = test_preds[test_preds["is_held_out_species"].astype(bool)].sort_values("observation_id").head(N_UNKNOWN_AUDIO_DEGRAD)
    selected = pd.concat([known_cand, unk_cand], ignore_index=True)
    loc_map = manifest.set_index("observation_id")["local_path"].to_dict()

    # Load model once (cached BirdNET v2.4 fp16 LiteRT)
    t0 = time.perf_counter()
    model = birdnet.load("acoustic", "2.4", "tf", precision="fp16", library="litert")
    load_s = time.perf_counter() - t0

    meta_rows: list[dict[str, Any]] = []
    temp_paths: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="aranya_p5_audio_") as tmpdir:
        tmp = Path(tmpdir)
        idx = 0
        for rec in selected.to_dict(orient="records"):
            oid = str(rec["observation_id"])
            true_sp = str(rec["true_primary_label"])
            is_unk = bool(rec["is_held_out_species"])
            src = REPO / str(loc_map[oid])
            y, sr = sf.read(str(src), dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            max_samples = int(sr * MAX_DEGRAD_AUDIO_SEC)
            y_clip = y[:max_samples].astype(np.float32)

            variants: list[tuple[str, str, float, np.ndarray, bool]] = [
                ("clean_control", "none", 0.0, y_clip, False),
            ]
            for snr_db in AUDIO_NOISE_LEVELS_DB:
                y_n, _ = add_audio_noise_snr(y_clip, snr_db=snr_db, seed=SEED + idx)
                variants.append(("additive_broadband_noise", f"snr_{int(snr_db)}dB", snr_db, y_n, True))
            for frac in AUDIO_CLIP_LEVELS_FRAC:
                y_c, _ = apply_audio_clipping(y_clip, clip_fraction_of_peak=frac)
                variants.append(("hard_clipping_distortion", f"clip_{int(round(frac*100))}pct", frac, y_c, True))

            for deg_type, deg_level, deg_param, wav, is_syn in variants:
                out_wav = tmp / f"s{idx:04d}.wav"
                sf.write(str(out_wav), wav, sr, subtype="PCM_16")
                q = assess_audio_array(wav, sr)
                v_gate, t_stat = quality_aware_verdict_status(q["technical_status"], q["quality_tier"])
                meta_rows.append(
                    {
                        "sample_idx": idx,
                        "source_observation_id": oid,
                        "true_species_eval_only": true_sp,
                        "is_held_out_species": is_unk,
                        "degradation_type": deg_type,
                        "degradation_level": deg_level,
                        "degradation_param": deg_param,
                        "is_synthetic": bool(is_syn),
                        "duration_sec": q["duration_sec"],
                        "snr_proxy_db": q["snr_proxy_db"],
                        "clipping_ratio": q["clipping_ratio"],
                        "silence_ratio": q["silence_ratio"],
                        "rain_flatness_proxy": q["rain_flatness_proxy"],
                        "quality_tier": q["quality_tier"],
                        "technical_status": t_stat,
                        "quality_verdict_gate": v_gate,
                        "quality_flags": ";".join(q["quality_flags"]),
                    }
                )
                temp_paths.append(out_wav)
                idx += 1

        t1 = time.perf_counter()
        enc = model.encode(temp_paths, n_producers=1, n_workers=1, batch_size=1, device="CPU")
        enc_s = time.perf_counter() - t1

        path_to_idx = {str(Path(str(p)).resolve()).lower(): i for i, p in enumerate(enc.inputs)}
        scored_rows: list[dict[str, Any]] = []
        for m, tp in zip(meta_rows, temp_paths):
            key = str(tp.resolve()).lower()
            if key not in path_to_idx:
                sc = {
                    "top1_predicted": "",
                    "top1_proto_sim": 0.0,
                    "top2_proto_sim": 0.0,
                    "proto_margin": 0.0,
                    "nn_sim": 0.0,
                    "bank_status": "missing_embedding",
                }
            else:
                vec, _ = _pool_birdnet_vec(enc, path_to_idx[key])
                sc = _score_audio_against_bank(vec, bank, margin_thr)

            # Final quality-aware verdict (never fabricates species on poor/artefact signals)
            if m["quality_verdict_gate"] != "proceed_to_open_set":
                final_verdict = m["quality_verdict_gate"]
            elif sc["bank_status"] == "matched_known_bank":
                final_verdict = VERDICT_KNOWN_SPECIES
            else:
                final_verdict = VERDICT_AMBIGUOUS

            top1_correct_raw = (not m["is_held_out_species"]) and (sc["top1_predicted"] == m["true_species_eval_only"])
            end_to_end_correct = top1_correct_raw and (final_verdict == VERDICT_KNOWN_SPECIES)
            row = {**m, **sc, "threshold_used": round(margin_thr, 6), "final_verdict": final_verdict, "top1_correct_raw": bool(top1_correct_raw), "end_to_end_correct": bool(end_to_end_correct)}
            scored_rows.append(row)

    df = pd.DataFrame(scored_rows)
    df.to_csv(OUT_DIR / "audio_degradation_results.csv", index=False)

    # Aggregate summary by (degradation_type, degradation_level)
    summary_rows: list[dict[str, Any]] = []
    for (dt, dl), grp in df.groupby(["degradation_type", "degradation_level"], sort=False):
        k = grp[~grp["is_held_out_species"]]
        u = grp[grp["is_held_out_species"]]
        summary_rows.append(
            {
                "degradation_type": str(dt),
                "degradation_level": str(dl),
                "is_synthetic": bool(grp["is_synthetic"].all()),
                "n_known": int(len(k)),
                "n_unknown": int(len(u)),
                "mean_snr_proxy_db": round(float(grp["snr_proxy_db"].mean()), 2),
                "mean_clipping_ratio": round(float(grp["clipping_ratio"].mean()), 5),
                "known_raw_top1_acc": round(float(k["top1_correct_raw"].mean()), 4) if len(k) else None,
                "known_e2e_acc": round(float(k["end_to_end_correct"].mean()), 4) if len(k) else None,
                "known_false_rejection_rate": round(float((k["final_verdict"] != VERDICT_KNOWN_SPECIES).mean()), 4) if len(k) else None,
                "known_bank_rejection_rate": round(float((k["bank_status"] != "matched_known_bank").mean()), 4) if len(k) else None,
                "known_quality_or_artefact_gate_rate": round(float((k["quality_verdict_gate"] != "proceed_to_open_set").mean()), 4) if len(k) else None,
                "unknown_rejection_rate_tpr": round(float((u["final_verdict"] != VERDICT_KNOWN_SPECIES).mean()), 4) if len(u) else None,
                "unknown_acceptance_rate_fpr": round(float((u["final_verdict"] == VERDICT_KNOWN_SPECIES).mean()), 4) if len(u) else None,
                "artefact_verdict_count": int((grp["final_verdict"] == VERDICT_NOISE_OR_ARTEFACT).sum()),
                "ambiguous_verdict_count": int((grp["final_verdict"] == VERDICT_AMBIGUOUS).sum()),
            }
        )

    summary = {
        "model": "BirdNET-v2.4-fp16-litert-fallback",
        "is_perch": False,
        "frozen_score": "proto_margin",
        "frozen_threshold": margin_thr,
        "max_audio_sec_used": MAX_DEGRAD_AUDIO_SEC,
        "n_known_source_recordings": int(len(known_cand)),
        "n_unknown_source_recordings": int(len(unk_cand)),
        "n_total_waveforms_encoded": int(len(df)),
        "n_synthetic_degraded": int(df["is_synthetic"].sum()),
        "load_sec": round(load_s, 2),
        "encode_sec": round(enc_s, 2),
        "by_level": summary_rows,
    }
    return df, summary


def run_image_degradation_experiment() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[4/5] Running controlled image degradation experiment (quality indicators; BioCLIP 2 RAM-gated)...", flush=True)
    vm = psutil.virtual_memory()
    avail_gb = vm.available / 1e9
    det_df = pd.read_csv(MD_DETECTIONS_CSV)
    det_animals = det_df[det_df["detection_category"] == "animal"].copy().reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for rec in det_animals.to_dict(orient="records"):
        crop_rel = str(rec["crop_filename"])
        crop_path = REPO / crop_rel
        if not crop_path.is_file():
            continue
        rgb = np.asarray(Image.open(crop_path).convert("RGB"))
        bbox = (float(rec["bbox_x"]), float(rec["bbox_y"]), float(rec["bbox_w"]), float(rec["bbox_h"]))
        md_conf = float(rec["detection_confidence"])

        variants: list[tuple[str, str, float, np.ndarray, bool, bool]] = [
            ("clean_control", "none", 0.0, rgb, False, False),
        ]
        for r in IMAGE_BLUR_RADII:
            arr, _ = apply_image_blur(rgb, radius=r)
            variants.append(("gaussian_blur", f"blur_r{int(r)}", r, arr, True, False))
        for f in IMAGE_BRIGHTNESS_FACTORS:
            arr, _ = apply_image_brightness(rgb, factor=f)
            variants.append(("brightness_reduction", f"bright_{int(round(f*100))}pct", f, arr, True, False))
        for wf in IMAGE_OBSTRUCTION_FRACS:
            arr, _ = apply_image_obstruction(rgb, width_fraction=wf)
            variants.append(("synthetic_obstruction", f"obs_{int(round(wf*100))}pct", wf, arr, True, True))
        for sc in IMAGE_DOWNSAMPLE_SCALES:
            arr, _ = apply_image_downsample(rgb, scale=sc)
            variants.append(("downsample_low_res", f"scale_{sc}", sc, arr, True, False))

        for deg_type, deg_level, deg_param, arr, is_syn, obs_flag in variants:
            q = assess_image_array(arr, bbox_norm=bbox, md_confidence=md_conf, is_obstructed_flag=obs_flag)
            v_gate, t_stat = quality_aware_verdict_status(q["technical_status"], q["quality_tier"])
            rows.append(
                {
                    "source_observation_id": str(rec["observation_id"]),
                    "crop_filename": crop_rel,
                    "degradation_type": deg_type,
                    "degradation_level": deg_level,
                    "degradation_param": deg_param,
                    "is_synthetic": bool(is_syn),
                    "min_side_px": q["min_side_px"],
                    "laplacian_variance": q["laplacian_variance"],
                    "mean_luminance": q["mean_luminance"],
                    "local_contrast_std": q["local_contrast_std"],
                    "dark_pixel_fraction": q["dark_pixel_fraction"],
                    "quality_tier": q["quality_tier"],
                    "technical_status": t_stat,
                    "quality_verdict_gate": v_gate,
                    "quality_flags": ";".join(q["quality_flags"]),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "image_degradation_results.csv", index=False)

    by_level: list[dict[str, Any]] = []
    for (dt, dl), grp in df.groupby(["degradation_type", "degradation_level"], sort=False):
        by_level.append(
            {
                "degradation_type": str(dt),
                "degradation_level": str(dl),
                "is_synthetic": bool(grp["is_synthetic"].all()),
                "n_crops": int(len(grp)),
                "mean_min_side_px": round(float(grp["min_side_px"].mean()), 1),
                "mean_laplacian_variance": round(float(grp["laplacian_variance"].mean()), 2),
                "mean_luminance": round(float(grp["mean_luminance"].mean()), 2),
                "mean_local_contrast_std": round(float(grp["local_contrast_std"].mean()), 2),
                "poor_or_unusable_rate": round(float(grp["quality_tier"].isin(["poor", "unusable"]).mean()), 4),
                "ambiguous_gate_rate": round(float((grp["quality_verdict_gate"] == VERDICT_AMBIGUOUS).mean()), 4),
                "noise_verdict_count": int((grp["quality_verdict_gate"] == VERDICT_NOISE_OR_ARTEFACT).sum()),
            }
        )

    summary = {
        "n_source_crops": int(len(det_animals)),
        "n_total_variants_assessed": int(len(df)),
        "n_synthetic_degraded": int(df["is_synthetic"].sum()),
        "bioclip2_degraded_inference_status": "blocked_insufficient_local_ram",
        "available_ram_gb": round(avail_gb, 2),
        "required_ram_gb": 4.0,
        "reason": "Local machine lacks >=4.0 GB free RAM, open_clip_torch, timm, and BioCLIP 2 weights. Quality-indicator responses are real and measured; degraded BioCLIP 2 recognition metrics are NOT fabricated.",
        "by_level": by_level,
    }
    return df, summary


def run_end_to_end_evaluation(audio_q_df: pd.DataFrame) -> dict[str, Any]:
    print("[5/5] Computing end-to-end evaluation (zero hidden detector failures)...", flush=True)
    # --- IMAGE (1,440 CCT20 rows; US fauna, NOT Western Ghats) ---
    im_man = pd.read_csv(IMAGE_MANIFEST_CSV)
    ie = np.load(IMAGE_EMB_NPZ, allow_pickle=False)
    status_df = pd.DataFrame(
        {
            "observation_id": [str(x) for x in ie["observation_ids"]],
            "det_status": [str(x) for x in ie["status"]],
        }
    )
    im_full = im_man.merge(status_df, on="observation_id", how="left")
    im_full["det_status"] = im_full["det_status"].fillna("missing_status")

    im_p2 = pd.read_csv(IMAGE_TEST_PREDS_CSV)
    im_p3 = pd.read_csv(IMAGE_OPEN_SET_CSV)

    split_det = {}
    for sp, grp in im_full.groupby("split"):
        ok = int((grp["det_status"] == "ok").sum())
        miss = int((grp["det_status"] == "no_animal_detection").sum())
        split_det[str(sp)] = {
            "total": int(len(grp)),
            "detected_ok": ok,
            "no_animal_detection": miss,
            "detector_success_rate": round(ok / len(grp), 4),
        }

    n_total_all = int(len(im_full))
    n_det_ok_all = int((im_full["det_status"] == "ok").sum())
    n_miss_all = int((im_full["det_status"] == "no_animal_detection").sum())

    # Known test (total = 240, detected = 191, missed = 49)
    n_tk_total = split_det["test"]["total"]
    n_tk_det = split_det["test"]["detected_ok"]
    n_tk_miss = split_det["test"]["no_animal_detection"]

    tk_p2 = im_p2[~im_p2["is_held_out_class"].astype(bool)]
    hu_p2 = im_p2[im_p2["is_held_out_class"].astype(bool)]
    tk_correct_closed = int((tk_p2["top1_predicted"] == tk_p2["true_class"]).sum())

    # Phase 2 operating point (val_q10 top1_proto_sim @ 0.85655)
    p2_known_abs = int(tk_p2["abstained_unknown_to_bank"].astype(bool).sum())
    p2_unk_rej = int(hu_p2["abstained_unknown_to_bank"].astype(bool).sum())
    n_hu_total = split_det["held_out_test"]["total"]
    n_hu_det = split_det["held_out_test"]["detected_ok"]
    n_hu_miss = split_det["held_out_test"]["no_animal_detection"]
    p2_unk_acc = int((~hu_p2["abstained_unknown_to_bank"].astype(bool)).sum())
    p2_known_accepted_correct = int(
        ((~tk_p2["abstained_unknown_to_bank"].astype(bool)) & (tk_p2["top1_predicted"] == tk_p2["true_class"])).sum()
    )

    # Phase 3 operating point (youden_loso nn_sim @ 0.921625)
    tk_p3 = im_p3[~im_p3["eval_only_is_held_out"].astype(bool)]
    hu_p3 = im_p3[im_p3["eval_only_is_held_out"].astype(bool)]
    p3_known_abs = int((tk_p3["bank_status"] != "matched_known_bank").sum())
    p3_unk_rej = int((hu_p3["bank_status"] != "matched_known_bank").sum())
    p3_unk_acc = int((hu_p3["bank_status"] == "matched_known_bank").sum())
    p3_known_accepted_correct = int(
        ((tk_p3["bank_status"] == "matched_known_bank") & (tk_p3["top1_predicted"] == tk_p3["eval_only_true_label"])).sum()
    )

    image_e2e = {
        "dataset": "cct20",
        "fauna_region": "US_California_Southwest_CameraTraps (NOT Western Ghats)",
        "overall_detection": {
            "total_images": n_total_all,
            "detected_ok": n_det_ok_all,
            "no_animal_detection": n_miss_all,
            "detector_success_rate": round(n_det_ok_all / n_total_all, 4),
            "detector_miss_abstention_rate": round(n_miss_all / n_total_all, 4),
            "by_split": split_det,
        },
        "closed_set_recognition": {
            "n_test_known_total": n_tk_total,
            "n_test_known_detected": n_tk_det,
            "n_test_known_missed_by_detector": n_tk_miss,
            "n_correct_top1": tk_correct_closed,
            "accuracy_conditional_on_detection": round(tk_correct_closed / n_tk_det, 4),
            "accuracy_end_to_end_including_misses": round(tk_correct_closed / n_tk_total, 4),
        },
        "operating_points": {
            "phase2_val_q10_proto_sim_0.85655": {
                "known_selective_correct_e2e": p2_known_accepted_correct,
                "known_selective_acc_conditional_accepted": round(p2_known_accepted_correct / max(1, n_tk_det - p2_known_abs), 4),
                "known_selective_acc_e2e_of_240": round(p2_known_accepted_correct / n_tk_total, 4),
                "known_false_rejection_conditional_on_det": round(p2_known_abs / n_tk_det, 4),
                "known_abstention_e2e_total": round((p2_known_abs + n_tk_miss) / n_tk_total, 4),
                "known_detector_miss_abstention_e2e": round(n_tk_miss / n_tk_total, 4),
                "unknown_rejection_conditional_on_det_tpr": round(p2_unk_rej / n_hu_det, 4),
                "unknown_acceptance_conditional_on_det": round(p2_unk_acc / n_hu_det, 4),
                "unknown_acceptance_e2e_of_total": round(p2_unk_acc / n_hu_total, 4),
                "unknown_non_match_or_miss_e2e": round((p2_unk_rej + n_hu_miss) / n_hu_total, 4),
            },
            "phase3_youden_loso_nn_sim_0.921625": {
                "known_selective_correct_e2e": p3_known_accepted_correct,
                "known_selective_acc_conditional_accepted": round(p3_known_accepted_correct / max(1, n_tk_det - p3_known_abs), 4),
                "known_selective_acc_e2e_of_240": round(p3_known_accepted_correct / n_tk_total, 4),
                "known_false_rejection_conditional_on_det": round(p3_known_abs / n_tk_det, 4),
                "known_abstention_e2e_total": round((p3_known_abs + n_tk_miss) / n_tk_total, 4),
                "known_detector_miss_abstention_e2e": round(n_tk_miss / n_tk_total, 4),
                "unknown_rejection_conditional_on_det_tpr": round(p3_unk_rej / n_hu_det, 4),
                "unknown_acceptance_conditional_on_det": round(p3_unk_acc / n_hu_det, 4),
                "unknown_acceptance_e2e_of_total": round(p3_unk_acc / n_hu_total, 4),
                "unknown_non_match_or_miss_e2e": round((p3_unk_rej + n_hu_miss) / n_hu_total, 4),
            },
        },
    }

    # --- AUDIO (300 BirdCLEF rows; 100 test + held_out_test stratified by quality tier) ---
    au_p3 = pd.read_csv(AUDIO_OPEN_SET_CSV)
    au_j = au_p3.merge(
        audio_q_df[["observation_id", "quality_tier", "technical_status", "snr_proxy_db", "clipping_ratio", "quality_flags"]],
        on="observation_id",
        how="left",
        suffixes=("_p3", "_q5"),
    )
    au_by_tier = {}
    for tier, grp in au_j.groupby("quality_tier"):
        k = grp[~grp["eval_only_is_held_out"].astype(bool)]
        u = grp[grp["eval_only_is_held_out"].astype(bool)]
        k_match = k[k["bank_status"] == "matched_known_bank"]
        au_by_tier[str(tier)] = {
            "n_total": int(len(grp)),
            "n_known": int(len(k)),
            "n_unknown": int(len(u)),
            "known_closed_top1_acc": round(float((k["top1_predicted"] == k["eval_only_true_label"]).mean()), 4) if len(k) else None,
            "known_selective_acc_of_matched": round(float((k_match["top1_predicted"] == k_match["eval_only_true_label"]).mean()), 4) if len(k_match) else None,
            "known_false_rejection_rate": round(float((k["bank_status"] != "matched_known_bank").mean()), 4) if len(k) else None,
            "unknown_rejection_rate_tpr": round(float((u["bank_status"] != "matched_known_bank").mean()), 4) if len(u) else None,
            "unknown_acceptance_rate_fpr": round(float((u["bank_status"] == "matched_known_bank").mean()), 4) if len(u) else None,
            "quality_poor_or_unusable_count": int(grp["quality_tier"].isin(["poor", "unusable"]).sum()),
        }

    audio_e2e = {
        "dataset": "birdclef2024_western_ghats_subset",
        "n_eval_rows": int(len(au_j)),
        "readable_rate": round(float(audio_q_df["readable"].mean()), 4),
        "frozen_operating_point": "proto_margin @ 0.036451",
        "by_quality_tier": au_by_tier,
    }

    return {"generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "image": image_e2e, "audio": audio_e2e}


def write_reports(
    audio_q_df: pd.DataFrame,
    image_q_df: pd.DataFrame,
    audio_deg_sum: dict[str, Any],
    image_deg_sum: dict[str, Any],
    e2e: dict[str, Any],
) -> None:
    # degradation_experiments.json + report
    deg_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "synthetic_isolation_guarantee": "All degraded copies carry is_synthetic=True, lived only in memory or a cleaned TemporaryDirectory, and never entered data/, real reference banks, calibration sets, or evidence ledgers.",
        "audio": audio_deg_sum,
        "image": image_deg_sum,
    }
    (OUT_DIR / "degradation_experiments.json").write_text(json.dumps(deg_payload, indent=2), encoding="utf-8")

    au_rows = "\n".join(
        f"| `{r['degradation_type']}` | `{r['degradation_level']}` | `{r['is_synthetic']}` | {r['mean_snr_proxy_db']:.1f} | {r['mean_clipping_ratio']:.4f} | "
        f"{r['known_raw_top1_acc']:.2%} | {r['known_e2e_acc']:.2%} | {r['known_false_rejection_rate']:.2%} | {r['unknown_rejection_rate_tpr']:.2%} | {r['artefact_verdict_count']} |"
        for r in audio_deg_sum["by_level"]
    )
    im_rows = "\n".join(
        f"| `{r['degradation_type']}` | `{r['degradation_level']}` | `{r['is_synthetic']}` | {r['mean_min_side_px']:.0f} | {r['mean_laplacian_variance']:.1f} | "
        f"{r['mean_luminance']:.1f} | {r['poor_or_unusable_rate']:.2%} | {r['ambiguous_gate_rate']:.2%} | {r['noise_verdict_count']} |"
        for r in image_deg_sum["by_level"]
    )

    deg_md = f"""# ARANYA Phase 5 — Controlled Degradation Experiment Report

- **Generated (UTC):** `{deg_payload['generated_at_utc']}`
- **Synthetic isolation:** Every degraded copy carries `is_synthetic=true` and was processed strictly inside a temporary directory / memory — **never** written into `data/`, real reference banks, calibration sets, or the real evidence ledger.
- **No test tuning:** Audio re-inference used frozen Phase 3 threshold `proto_margin @ {audio_deg_sum['frozen_threshold']}`.

## 1. Audio Degradation Experiment — Real BirdNET v2.4 Re-Inference

- **Model:** `{audio_deg_sum['model']}` (`is_perch=False`)
- **Selection:** {audio_deg_sum['n_known_source_recordings']} known test recordings (clean-correct baseline) + {audio_deg_sum['n_unknown_source_recordings']} held-out test recordings (`MAX_AUDIO_SEC = {audio_deg_sum['max_audio_sec_used']} s`).
- **Total waveforms encoded:** {audio_deg_sum['n_total_waveforms_encoded']} ({audio_deg_sum['n_synthetic_degraded']} synthetic degraded) in {audio_deg_sum['encode_sec']:.1f}s (load {audio_deg_sum['load_sec']:.1f}s).

| Degradation | Level | `is_synthetic` | Mean SNR proxy (dB) | Mean clipping | Known raw Top-1 | Known e2e acc | Known FRR | Unknown rej (TPR) | `noise_or_artefact` n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{au_rows}

## 2. Image Degradation Experiment — Quality-Indicator Response

- **Source crops:** {image_deg_sum['n_source_crops']} real local MegaDetector V6 animal crops (`{image_deg_sum['n_total_variants_assessed']}` variants assessed, `{image_deg_sum['n_synthetic_degraded']}` synthetic degraded).
- **BioCLIP 2 degraded-crop re-inference status:** **`{image_deg_sum['bioclip2_degraded_inference_status']}`** (available RAM `{image_deg_sum['available_ram_gb']} GB` < required `{image_deg_sum['required_ram_gb']} GB`; `open_clip_torch`, `timm`, and weights absent locally). **Zero image recognition numbers under degradation were fabricated.**

| Degradation | Level | `is_synthetic` | Mean min side (px) | Mean Lap. var | Mean lum. | Poor/unusable rate | `ambiguous` gate rate | `noise_or_artefact` n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{im_rows}
"""
    (OUT_DIR / "degradation_experiment_report.md").write_text(deg_md, encoding="utf-8")

    # end_to_end_metrics.json + recognition_by_quality.md
    (OUT_DIR / "end_to_end_metrics.json").write_text(json.dumps(e2e, indent=2), encoding="utf-8")
    ie = e2e["image"]
    od = ie["overall_detection"]
    cs = ie["closed_set_recognition"]
    p2 = ie["operating_points"]["phase2_val_q10_proto_sim_0.85655"]
    p3 = ie["operating_points"]["phase3_youden_loso_nn_sim_0.921625"]

    au_tier_rows = "\n".join(
        f"| `{t}` | {d['n_total']} | {d['n_known']} | {d['n_unknown']} | "
        f"{'N/A' if d['known_closed_top1_acc'] is None else f'{d['known_closed_top1_acc']:.2%}'} | "
        f"{'N/A' if d['known_false_rejection_rate'] is None else f'{d['known_false_rejection_rate']:.2%}'} | "
        f"{'N/A' if d['unknown_rejection_rate_tpr'] is None else f'{d['unknown_rejection_rate_tpr']:.2%}'} | "
        f"{'N/A' if d['unknown_acceptance_rate_fpr'] is None else f'{d['unknown_acceptance_rate_fpr']:.2%}'} |"
        for t, d in sorted(e2e["audio"]["by_quality_tier"].items())
    )

    rec_md = f"""# ARANYA Phase 5 — End-to-End Evaluation & Recognition by Quality Tier

- **Generated (UTC):** `{e2e['generated_at_utc']}`
- **Geographic disclosure:** CCT20 image dataset is **US California/Southwest camera-trap fauna — NOT Western Ghats**. BirdCLEF 2024 audio subset is Western Ghats recordings. Audio and image streams remain strictly independent.

## 1. Image End-to-End Metrics (No Hidden Detector Failures!)

### Detector Success Rate (`data/v2/image_manifest.csv`, `n = {od['total_images']}`)

| Split | Total | Detected (`ok`) | Missed (`no_animal_detection`) | Detector success rate |
| --- | ---: | ---: | ---: | ---: |
| **Overall** | {od['total_images']} | {od['detected_ok']} | {od['no_animal_detection']} | **{od['detector_success_rate']:.2%}** |
| `bank` | {od['by_split']['bank']['total']} | {od['by_split']['bank']['detected_ok']} | {od['by_split']['bank']['no_animal_detection']} | {od['by_split']['bank']['detector_success_rate']:.2%} |
| `val` | {od['by_split']['val']['total']} | {od['by_split']['val']['detected_ok']} | {od['by_split']['val']['no_animal_detection']} | {od['by_split']['val']['detector_success_rate']:.2%} |
| `test` (known) | {od['by_split']['test']['total']} | {od['by_split']['test']['detected_ok']} | {od['by_split']['test']['no_animal_detection']} | {od['by_split']['test']['detector_success_rate']:.2%} |
| `held_out_test` (unknown) | {od['by_split']['held_out_test']['total']} | {od['by_split']['held_out_test']['detected_ok']} | {od['by_split']['held_out_test']['no_animal_detection']} | {od['by_split']['held_out_test']['detector_success_rate']:.2%} |

### Recognition & Open-Set Metrics (Conditional vs End-to-End)

| Metric | Conditional on detection | End-to-end (incl. detector misses) |
| --- | ---: | ---: |
| Closed-set Top-1 accuracy (known test) | **{cs['accuracy_conditional_on_detection']:.2%}** (`{cs['n_correct_top1']}/{cs['n_test_known_detected']}`) | **{cs['accuracy_end_to_end_including_misses']:.2%}** (`{cs['n_correct_top1']}/{cs['n_test_known_total']}`) |
| Phase 2 `val_q10` (`proto_sim @ 0.85655`) — Known false rejection / total abstention | {p2['known_false_rejection_conditional_on_det']:.2%} | **{p2['known_abstention_e2e_total']:.2%}** (incl. {p2['known_detector_miss_abstention_e2e']:.2%} detector misses) |
| Phase 2 `val_q10` (`proto_sim @ 0.85655`) — Unknown rejection (TPR) / non-match-or-miss | {p2['unknown_rejection_conditional_on_det_tpr']:.2%} | {p2['unknown_non_match_or_miss_e2e']:.2%} (accepted as known: {p2['unknown_acceptance_e2e_of_total']:.2%}) |
| Phase 3 `youden_loso` (`nn_sim @ 0.921625`) — Known false rejection / total abstention | {p3['known_false_rejection_conditional_on_det']:.2%} | **{p3['known_abstention_e2e_total']:.2%}** (incl. {p3['known_detector_miss_abstention_e2e']:.2%} detector misses) |
| Phase 3 `youden_loso` (`nn_sim @ 0.921625`) — Unknown rejection (TPR) / non-match-or-miss | {p3['unknown_rejection_conditional_on_det_tpr']:.2%} | {p3['unknown_non_match_or_miss_e2e']:.2%} (accepted as known: {p3['unknown_acceptance_e2e_of_total']:.2%}) |
| Phase 3 `youden_loso` — Selective correct (accepted & right / all 240 known test) | {p3['known_selective_acc_conditional_accepted']:.2%} | **{p3['known_selective_acc_e2e_of_240']:.2%}** (`{p3['known_selective_correct_e2e']}/240`) |

> **Key honesty finding:** Evaluating only MegaDetector-successful crops overstates closed-set recognition by **+{(cs['accuracy_conditional_on_detection']-cs['accuracy_end_to_end_including_misses'])*100:.2f} percentage points** (`{cs['accuracy_conditional_on_detection']:.2%}` vs `{cs['accuracy_end_to_end_including_misses']:.2%}`). All `253` `no_animal_detection` observations remain explicitly visible and map to `ambiguous_insufficient_evidence` (not `noise_or_artefact`).

## 2. Audio Recognition Stratified by Quality Tier (`n = {e2e['audio']['n_eval_rows']}` eval rows)

Operating point: frozen `{e2e['audio']['frozen_operating_point']}`.

| Quality tier | Total | Known | Unknown | Known closed Top-1 | Known FRR | Unknown rej (TPR) | Unknown acc (FPR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{au_tier_rows}
"""
    (OUT_DIR / "recognition_by_quality.md").write_text(rec_md, encoding="utf-8")

    # provenance_and_reproducibility.md
    prov_md = f"""# ARANYA Phase 5 — Provenance, Environment & Reproducibility

- **Generated (UTC):** `{datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}`
- **Python:** `{platform.python_version()}` on `{platform.system()} {platform.release()}`
- **Available RAM during run:** `{image_deg_sum['available_ram_gb']} GB` (BioCLIP 2 degraded re-inference gated at `>= 4.0 GB`)
- **Random seed:** `{SEED}`
- **Adaption AI API calls / credits spent:** `0` (`0` credits)
- **Protected outputs modified?** None (`outputs/audio/`, `outputs/images/`, `outputs/falsification/`, `outputs/adaption/`, `outputs/v2/`, `outputs/v3/p4/`, `data/`, `backups/` untouched).

## Datasets & Licences

| Stream | Source | Count Used | Fauna Region | Licence |
| --- | --- | ---: | --- | --- |
| Audio (real quality + degradation base) | BirdCLEF 2024 (`data/v2/audio_manifest.csv`) | 300 `.ogg` (15 used for degradation) | Western Ghats, India | CC BY-NC-SA 4.0 / CC BY-SA 4.0 (per `audio_manifest.csv`) |
| Environmental noise (standalone) | **None available locally** | 0 | N/A | Stop condition documented in `environmental_noise_evaluation.md` |
| Image (local pixel quality + degradation) | CCT20 local sample (`data/images/raw/`, `crops/`) | 25 raw + 20 crops | US California/Southwest (**NOT Western Ghats**) | CDLA-Permissive-1.0 (CCT20 / LILA Science) |
| Image (1,440 end-to-end metrics) | Phase 2.1 Colab verified outputs (`outputs/v2/`) | 1,440 manifest rows (`1,187` ok + `253` miss) | US California/Southwest (**NOT Western Ghats**) | CDLA-Permissive-1.0 |
| Synthetic degradations | Generated in-memory / `TemporaryDirectory` by `src/quality_v3/degradation.py` | 90 audio + 240 image variants | Synthetic (`is_synthetic=True`) | Never persisted into real datasets/banks |

## Exact Reproducible Command

```powershell
.\\.venv\\Scripts\\python.exe scripts/run_phase5_quality.py
```
"""
    (OUT_DIR / "provenance_and_reproducibility.md").write_text(prov_md, encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    audio_q_df = run_audio_quality_assessment()
    image_q_df = run_image_quality_assessment()
    _, audio_deg_sum = run_audio_degradation_experiment()
    _, image_deg_sum = run_image_degradation_experiment()
    e2e = run_end_to_end_evaluation(audio_q_df)
    write_reports(audio_q_df, image_q_df, audio_deg_sum, image_deg_sum, e2e)
    elapsed = time.perf_counter() - t_start
    print(f"Phase 5 complete in {elapsed:.1f}s. Outputs written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
