"""ARANYA Phase 5.1: Adaptive audio activity & silence assessment.

Replaces the naive global absolute RMS silence threshold (`frame_rms < 0.01`, >= 90%)
with peak-relative activity detection, adaptive noise-floor estimation, short-time
RMS distribution analysis, and usable active duration.

Quiet natural recordings and sparse bird calls over low noise floors are NOT
classified as corrupted/unusable without objective evidence (empty/digital silence,
flat no-event floor, duration < 1 s, decode error, or severe clipping >= 1%).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Conservative, literature-grounded acoustic activity thresholds
# (never tuned on final test partitions)
MIN_DURATION_SEC = 1.0
SHORT_WARN_SEC = 5.0
DIGITAL_SILENCE_PEAK = 1e-4  # -80 dBFS
DIGITAL_FLOOR_DBFS = -80.0
ADAPTIVE_MARGIN_ABOVE_FLOOR_DB = 6.0
PEAK_RELATIVE_WINDOW_DB = 30.0
MIN_USABLE_ACTIVE_SEC = 0.15
MIN_EVENT_PROMINENCE_DB = 6.0
LOW_AMPLITUDE_CAUTION_PEAK = 0.08
SPARSE_ACTIVITY_CAUTION_RATIO = 0.10
LOW_SNR_CAUTION_DB = 6.0
VERY_LOW_SNR_POOR_DB = 3.0

CLIP_ARTEFACT_RATIO = 0.01
CLIP_CAUTION_RATIO = 0.001
WIND_CAUTION_RATIO = 0.45
INSECT_CAUTION_RATIO = 0.45
RAIN_FLATNESS_CAUTION = 0.45
SPEECH_BAND_CAUTION_RATIO = 0.70
LEGACY_ABS_SILENCE_RMS = 0.01  # Retained ONLY for side-by-side Phase 5 comparison


def assess_audio_activity_array(
    signal: np.ndarray,
    sample_rate_hz: int,
    frame_sec: float = 0.05,
) -> dict[str, Any]:
    """Compute adaptive acoustic activity, noise-floor, RMS distribution, and quality metrics."""
    y = np.asarray(signal, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    had_nonfinite = bool(not np.all(np.isfinite(y)))
    y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
    n = len(y)
    sr = max(int(sample_rate_hz), 1)
    dur = n / sr

    if n == 0 or dur < 0.05:
        return {
            "readable": False,
            "duration_sec": round(dur, 3),
            "sample_rate_hz": sr,
            "peak_amplitude": 0.0,
            "peak_dbfs": -120.0,
            "rms_db": -120.0,
            "crest_factor_db": 0.0,
            "frame_db_p10": -120.0,
            "frame_db_p20": -120.0,
            "frame_db_p50": -120.0,
            "frame_db_p90": -120.0,
            "frame_db_p95": -120.0,
            "frame_db_max": -120.0,
            "noise_floor_db": -120.0,
            "snr_p95_p10_db": 0.0,
            "peak_above_floor_db": 0.0,
            "active_frame_count": 0,
            "total_frame_count": 0,
            "active_frame_ratio": 0.0,
            "active_duration_sec": 0.0,
            "adaptive_silence_ratio": 1.0,
            "legacy_abs_silence_ratio": 1.0,
            "clipping_ratio": 0.0,
            "wind_energy_ratio": 0.0,
            "speech_band_ratio": 0.0,
            "insect_band_ratio": 0.0,
            "rain_flatness_proxy": 0.0,
            "activity_profile": "empty_or_too_short",
            "quality_tier": "unusable",
            "technical_status": "corrupt_signal",
            "quality_flags": ["empty_or_too_short"],
            "environmental_noise_classification_validated": False,
        }

    abs_y = np.abs(y)
    peak = float(np.max(abs_y))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-6)))
    rms = float(np.sqrt(np.mean(y * y)) + 1e-12)
    rms_db = float(20.0 * np.log10(max(rms, 1e-6)))
    crest_db = float(max(0.0, peak_dbfs - rms_db))
    clipping_ratio = float(np.mean(abs_y >= 0.99))

    # Short-time frame RMS distribution
    hop = max(int(sr * frame_sec), 64)
    n_frames = max(n // hop, 1)
    usable_n = n_frames * hop
    if n >= hop:
        frames = y[:usable_n].reshape(n_frames, hop)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    else:
        frame_rms = np.array([rms], dtype=np.float32)

    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    p10, p20, p50, p90, p95 = [float(np.quantile(frame_db, q)) for q in (0.10, 0.20, 0.50, 0.90, 0.95)]
    f_max = float(np.max(frame_db))
    noise_floor_db = p20
    snr_p95_p10 = float(max(0.0, p95 - p10))
    peak_above_floor = float(max(0.0, f_max - noise_floor_db))

    # Adaptive peak-relative & noise-floor-relative activity mask
    active_thresh_db = max(
        DIGITAL_FLOOR_DBFS,
        noise_floor_db + ADAPTIVE_MARGIN_ABOVE_FLOOR_DB,
        f_max - PEAK_RELATIVE_WINDOW_DB,
    )
    active_mask = frame_db > active_thresh_db
    active_count = int(np.sum(active_mask))
    total_frames = int(len(frame_rms))
    active_ratio = float(active_count / max(total_frames, 1))
    frame_dur_s = hop / sr if n >= hop else dur
    active_dur_s = float(min(dur, active_count * frame_dur_s))
    adaptive_silence_ratio = float(1.0 - active_ratio)

    # Legacy absolute silence metric (for side-by-side audit comparison only)
    legacy_abs_silence_ratio = float(np.mean(frame_rms < LEGACY_ABS_SILENCE_RMS))

    # Spectral screening proxies (NOT validated environmental-noise classifiers)
    max_fft_n = min(n, sr * 30)
    seg = y[:max_fft_n]
    win = np.hanning(len(seg)).astype(np.float32)
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    total_energy = float(np.sum(spec)) + 1e-18

    def _band_ratio(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs < f_hi)
        return float(np.sum(spec[m]) / total_energy) if np.any(m) else 0.0

    wind_ratio = _band_ratio(0.0, 300.0)
    speech_ratio = _band_ratio(300.0, 3400.0)
    insect_ratio = _band_ratio(3000.0, 10000.0)
    m_bb = (freqs >= 500.0) & (freqs < min(8000.0, sr * 0.5))
    if np.any(m_bb):
        bb = spec[m_bb] + 1e-18
        rain_flat = float(np.clip(np.exp(np.mean(np.log(bb))) / max(float(np.mean(bb)), 1e-18), 0.0, 1.0))
    else:
        rain_flat = 0.0

    flags: list[str] = []
    if had_nonfinite:
        flags.append("nonfinite_samples_sanitized")
    if dur < MIN_DURATION_SEC:
        flags.append("too_short_lt_1s")
    elif dur < SHORT_WARN_SEC:
        flags.append("short_clip_lt_5s")

    is_digital_silence = peak < DIGITAL_SILENCE_PEAK
    is_clipped_artefact = clipping_ratio >= CLIP_ARTEFACT_RATIO
    is_flat_no_event = (not is_clipped_artefact) and (active_dur_s < MIN_USABLE_ACTIVE_SEC) and (peak_above_floor < MIN_EVENT_PROMINENCE_DB)

    if is_digital_silence:
        flags.append("true_digital_silence")
    elif is_flat_no_event:
        flags.append("flat_no_acoustic_events")
    elif not is_clipped_artefact and active_ratio < SPARSE_ACTIVITY_CAUTION_RATIO:
        flags.append("sparse_valid_activity")

    if not is_digital_silence and peak < LOW_AMPLITUDE_CAUTION_PEAK:
        flags.append("low_overall_amplitude_quiet")
    if is_clipped_artefact:
        flags.append("severe_clipping_distortion")
    elif clipping_ratio >= CLIP_CAUTION_RATIO:
        flags.append("minor_clipping")
    if snr_p95_p10 < LOW_SNR_CAUTION_DB and not is_digital_silence:
        flags.append("low_snr_proxy")
    if wind_ratio >= WIND_CAUTION_RATIO:
        flags.append("wind_proxy_low_freq_energy")
    if insect_ratio >= INSECT_CAUTION_RATIO:
        flags.append("insect_proxy_high_freq_energy")
    if rain_flat >= RAIN_FLATNESS_CAUTION:
        flags.append("rain_or_broadband_noise_proxy")
    if speech_ratio >= SPEECH_BAND_CAUTION_RATIO:
        flags.append("speech_band_concentration_proxy")

    # Activity profile label (descriptive, transparent)
    if dur < MIN_DURATION_SEC:
        profile = "too_short"
    elif is_digital_silence:
        profile = "digital_silence_empty"
    elif is_clipped_artefact:
        profile = "clipped_distorted"
    elif is_flat_no_event:
        profile = "flat_noise_no_events"
    elif active_ratio < SPARSE_ACTIVITY_CAUTION_RATIO:
        profile = "sparse_valid_signal"
    elif peak < LOW_AMPLITUDE_CAUTION_PEAK:
        profile = "quiet_valid_signal"
    else:
        profile = "active_signal"

    # Principled tier & technical_status (quiet/sparse natural calls are NEVER corrupted!)
    if dur < MIN_DURATION_SEC or is_digital_silence:
        tier = "unusable"
        tech = "corrupt_signal"
    elif is_clipped_artefact:
        tier = "poor"
        tech = "confirmed_artefact"
    elif is_flat_no_event:
        tier = "unusable"
        tech = "corrupt_signal"
    elif snr_p95_p10 < VERY_LOW_SNR_POOR_DB and active_dur_s < 0.50:
        tier = "poor"
        tech = "low_signal_quality"  # Gates to ambiguous_insufficient_evidence, NOT noise_or_artefact!
    elif any(
        f in flags
        for f in (
            "sparse_valid_activity",
            "low_overall_amplitude_quiet",
            "low_snr_proxy",
            "wind_proxy_low_freq_energy",
            "rain_or_broadband_noise_proxy",
            "short_clip_lt_5s",
            "minor_clipping",
            "nonfinite_samples_sanitized",
        )
    ):
        tier = "caution"
        tech = "ok"
    else:
        tier = "clean"
        tech = "ok"

    return {
        "readable": True,
        "duration_sec": round(dur, 3),
        "sample_rate_hz": sr,
        "peak_amplitude": round(peak, 5),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_db": round(rms_db, 2),
        "crest_factor_db": round(crest_db, 2),
        "frame_db_p10": round(p10, 2),
        "frame_db_p20": round(p20, 2),
        "frame_db_p50": round(p50, 2),
        "frame_db_p90": round(p90, 2),
        "frame_db_p95": round(p95, 2),
        "frame_db_max": round(f_max, 2),
        "noise_floor_db": round(noise_floor_db, 2),
        "snr_p95_p10_db": round(snr_p95_p10, 2),
        "peak_above_floor_db": round(peak_above_floor, 2),
        "active_frame_count": active_count,
        "total_frame_count": total_frames,
        "active_frame_ratio": round(active_ratio, 5),
        "active_duration_sec": round(active_dur_s, 3),
        "adaptive_silence_ratio": round(adaptive_silence_ratio, 5),
        "legacy_abs_silence_ratio": round(legacy_abs_silence_ratio, 5),
        "clipping_ratio": round(clipping_ratio, 6),
        "wind_energy_ratio": round(wind_ratio, 4),
        "speech_band_ratio": round(speech_ratio, 4),
        "insect_band_ratio": round(insect_ratio, 4),
        "rain_flatness_proxy": round(rain_flat, 4),
        "activity_profile": profile,
        "quality_tier": tier,
        "technical_status": tech,
        "quality_flags": flags,
        "environmental_noise_classification_validated": False,
    }


def assess_audio_activity_file(path: Path | str, max_sec: float | None = None) -> dict[str, Any]:
    p = Path(path)
    try:
        y, sr = sf.read(str(p), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if max_sec is not None:
            y = y[: int(sr * max_sec)]
        return assess_audio_activity_array(y, sr)
    except Exception as exc:
        return {
            "readable": False,
            "duration_sec": 0.0,
            "sample_rate_hz": 0,
            "peak_amplitude": 0.0,
            "peak_dbfs": -120.0,
            "rms_db": -120.0,
            "crest_factor_db": 0.0,
            "frame_db_p10": -120.0,
            "frame_db_p20": -120.0,
            "frame_db_p50": -120.0,
            "frame_db_p90": -120.0,
            "frame_db_p95": -120.0,
            "frame_db_max": -120.0,
            "noise_floor_db": -120.0,
            "snr_p95_p10_db": 0.0,
            "peak_above_floor_db": 0.0,
            "active_frame_count": 0,
            "total_frame_count": 0,
            "active_frame_ratio": 0.0,
            "active_duration_sec": 0.0,
            "adaptive_silence_ratio": 1.0,
            "legacy_abs_silence_ratio": 1.0,
            "clipping_ratio": 0.0,
            "wind_energy_ratio": 0.0,
            "speech_band_ratio": 0.0,
            "insect_band_ratio": 0.0,
            "rain_flatness_proxy": 0.0,
            "activity_profile": "decode_error",
            "quality_tier": "unusable",
            "technical_status": "corrupt_signal",
            "quality_flags": [f"decode_error:{type(exc).__name__}"],
            "environmental_noise_classification_validated": False,
        }
