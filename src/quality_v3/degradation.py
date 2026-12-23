"""Workstreams 3 & 4: Controlled synthetic degradations (is_synthetic=True) & quality-aware safeguards.

Guarantees:
- Every degraded waveform/image carries `is_synthetic=True` metadata.
- Synthetic or poor-quality records are REJECTED from reference-bank calibration
  and candidate discovery via `assert_bank_and_calibration_eligible()`.
- Poor-quality biological observations receive `ambiguous_insufficient_evidence`,
  NEVER automatically `noise_or_artefact`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from src.falsification_engine.models import VERDICT_AMBIGUOUS, VERDICT_NOISE_OR_ARTEFACT


def add_audio_noise_snr(signal: np.ndarray, snr_db: float, seed: int = 42) -> tuple[np.ndarray, dict[str, Any]]:
    """Return noisy copy at target SNR (dB) with explicit is_synthetic=True provenance."""
    y = np.asarray(signal, dtype=np.float32)
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(y * y)) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape).astype(np.float32)
    degraded = np.clip(y + noise, -1.0, 1.0).astype(np.float32)
    return degraded, {
        "is_synthetic": True,
        "degradation_type": "additive_broadband_noise",
        "snr_db": snr_db,
        "seed": seed,
    }


def apply_audio_clipping(signal: np.ndarray, clip_fraction_of_peak: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Hard-clip waveform relative to its peak amplitude, then rescale to simulate distortion."""
    y = np.asarray(signal, dtype=np.float32)
    peak = float(np.max(np.abs(y))) + 1e-12
    thresh = max(peak * clip_fraction_of_peak, 1e-4)
    clipped = np.clip(y, -thresh, thresh)
    # Rescale back to full-scale to trigger saturation/clipping artefacts realistically
    rescaled = (clipped / thresh * 0.995).astype(np.float32)
    return rescaled, {
        "is_synthetic": True,
        "degradation_type": "hard_clipping_distortion",
        "clip_fraction_of_peak": clip_fraction_of_peak,
    }


def apply_image_blur(rgb: np.ndarray, radius: float) -> tuple[np.ndarray, dict[str, Any]]:
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    out = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.uint8)
    return out, {"is_synthetic": True, "degradation_type": "gaussian_blur", "radius": radius}


def apply_image_brightness(rgb: np.ndarray, factor: float) -> tuple[np.ndarray, dict[str, Any]]:
    arr = np.asarray(rgb, dtype=np.float32)
    out = np.clip(arr * factor, 0.0, 255.0).astype(np.uint8)
    return out, {"is_synthetic": True, "degradation_type": "brightness_reduction", "factor": factor}


def apply_image_obstruction(rgb: np.ndarray, width_fraction: float) -> tuple[np.ndarray, dict[str, Any]]:
    out = np.asarray(rgb, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    occ_w = max(1, int(round(w * width_fraction)))
    out[:, :occ_w] = 18  # dark vegetation/occlusion strip
    return out, {"is_synthetic": True, "degradation_type": "synthetic_obstruction", "width_fraction": width_fraction}


def apply_image_downsample(rgb: np.ndarray, scale: float) -> tuple[np.ndarray, dict[str, Any]]:
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    w, h = im.size
    nw = max(8, int(round(w * scale)))
    nh = max(8, int(round(h * scale)))
    out = np.asarray(im.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
    return out, {"is_synthetic": True, "degradation_type": "downsample_low_res", "scale": scale}


def quality_aware_verdict_status(
    technical_status: str,
    quality_tier: str,
    is_noise_only_evidence: bool = False,
) -> tuple[str, str]:
    """Map technical/quality flags to safe biological verdict without fabricating predictions.

    Returns (primary_verdict, technical_status).
    """
    if is_noise_only_evidence or technical_status in {"corrupt_signal", "confirmed_artefact", "confirmed_non_wildlife_trigger"}:
        return VERDICT_NOISE_OR_ARTEFACT, technical_status
    if quality_tier in {"poor", "unusable"} or technical_status in {
        "low_quality_image",
        "obstructed_animal",
        "detector_no_detection",
        "empty_unconfirmed",
        "missing_embedding",
    }:
        return VERDICT_AMBIGUOUS, technical_status
    return "proceed_to_open_set", technical_status


def assert_bank_and_calibration_eligible(records: list[dict[str, Any]]) -> None:
    """Block synthetic or poor/unusable observations from real banks, calibration, or discovery."""
    for rec in records:
        if rec.get("is_synthetic") is True:
            raise ValueError(f"Synthetic observation forbidden in real bank/calibration: {rec.get('observation_id')}")
        if rec.get("quality_tier") in {"poor", "unusable"}:
            raise ValueError(
                f"Poor/unusable observation forbidden in real bank/calibration: {rec.get('observation_id')} "
                f"(tier={rec.get('quality_tier')})"
            )
