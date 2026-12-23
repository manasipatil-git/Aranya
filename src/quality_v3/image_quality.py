"""Workstream 2: Measurable camera-trap image quality indicators (blur, exposure, size, obstruction, edge truncation).

Distinguishes image quality limitations from genuine absence of animals.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import convolve, sobel

# Conservative screening thresholds (never tuned on final test partitions)
BLUR_LAPLACIAN_POOR = 60.0
BLUR_LAPLACIAN_CAUTION = 150.0
MOTION_ANIS_CAUTION = 1.65
DARK_MEAN_POOR = 35.0
DARK_FRAC_CAUTION = 0.55
OVEREXP_FRAC_CAUTION = 0.30
LOW_RES_MIN_SIDE = 128
SMALL_CROP_AREA_FRAC = 0.01
LOW_CONTRAST_STD = 18.0
POOR_MD_CONF = 0.35

_LAPLACIAN_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def assess_image_array(
    rgb: np.ndarray,
    bbox_norm: tuple[float, float, float, float] | None = None,
    md_confidence: float | None = None,
    is_obstructed_flag: bool = False,
) -> dict[str, Any]:
    """Compute reproducible quality metrics on an RGB uint8 image or crop."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
        h, w = gray.shape
    else:
        h, w = arr.shape[:2]
        gray = (
            0.299 * arr[:, :, 0].astype(np.float32)
            + 0.587 * arr[:, :, 1].astype(np.float32)
            + 0.114 * arr[:, :, 2].astype(np.float32)
        )

    lap = convolve(gray, _LAPLACIAN_KERNEL, mode="reflect")
    lap_var = float(np.var(lap))

    gx = sobel(gray, axis=1, mode="reflect")
    gy = sobel(gray, axis=0, mode="reflect")
    ex = float(np.mean(np.abs(gx))) + 1e-6
    ey = float(np.mean(np.abs(gy))) + 1e-6
    motion_anis = float(max(ex, ey) / min(ex, ey))

    mean_lum = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    dark_frac = float(np.mean(gray < 25.0))
    bright_frac = float(np.mean(gray > 230.0))
    min_side = int(min(w, h))

    edge_touches = 0
    crop_area_frac: float | None = None
    if bbox_norm is not None:
        bx, by, bw, bh = bbox_norm
        crop_area_frac = float(bw * bh)
        eps = 0.002
        if bx <= eps:
            edge_touches += 1
        if by <= eps:
            edge_touches += 1
        if bx + bw >= 1.0 - eps:
            edge_touches += 1
        if by + bh >= 1.0 - eps:
            edge_touches += 1

    flags: list[str] = []
    if lap_var < BLUR_LAPLACIAN_POOR:
        flags.append("severe_defocus_blur")
    elif lap_var < BLUR_LAPLACIAN_CAUTION:
        flags.append("moderate_defocus_blur")
    if motion_anis >= MOTION_ANIS_CAUTION:
        flags.append("motion_blur_anisotropy")
    if mean_lum < DARK_MEAN_POOR or dark_frac >= DARK_FRAC_CAUTION:
        flags.append("underexposed_dark")
    if bright_frac >= OVEREXP_FRAC_CAUTION:
        flags.append("overexposed_bright")
    if min_side < LOW_RES_MIN_SIDE:
        flags.append("low_resolution")
    if crop_area_frac is not None and crop_area_frac < SMALL_CROP_AREA_FRAC:
        flags.append("small_animal_crop")
    if edge_touches >= 1:
        flags.append(f"edge_truncation:{edge_touches}_edges")
    if contrast_std < LOW_CONTRAST_STD or is_obstructed_flag:
        flags.append("possible_obstruction_or_low_contrast")
    if md_confidence is not None and md_confidence < POOR_MD_CONF:
        flags.append("poor_detector_confidence")

    # Determine tier & technical_status (NEVER claims animal absent / noise!)
    if is_obstructed_flag:
        tier = "poor"
        tech_status = "obstructed_animal"
    elif any(f in flags for f in ("severe_defocus_blur", "low_resolution", "underexposed_dark", "overexposed_bright")) and contrast_std < 30.0:
        tier = "poor"
        tech_status = "low_quality_image"
    elif "severe_defocus_blur" in flags or "low_resolution" in flags:
        tier = "poor"
        tech_status = "low_quality_image"
    elif flags:
        tier = "caution"
        tech_status = "ok"
    else:
        tier = "good"
        tech_status = "ok"

    return {
        "width_px": int(w),
        "height_px": int(h),
        "min_side_px": min_side,
        "laplacian_variance": round(lap_var, 2),
        "motion_blur_anisotropy": round(motion_anis, 3),
        "mean_luminance": round(mean_lum, 2),
        "local_contrast_std": round(contrast_std, 2),
        "dark_pixel_fraction": round(dark_frac, 4),
        "bright_pixel_fraction": round(bright_frac, 4),
        "crop_area_fraction": round(crop_area_frac, 5) if crop_area_frac is not None else None,
        "edge_touch_count": edge_touches,
        "md_confidence": round(float(md_confidence), 4) if md_confidence is not None else None,
        "quality_tier": tier,
        "technical_status": tech_status,
        "quality_flags": flags,
    }
