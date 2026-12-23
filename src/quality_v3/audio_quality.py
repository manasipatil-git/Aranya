"""Workstream 1: Measurable audio quality & environmental-noise screening indicators.

NOTE: Spectral band-energy ratios (wind <300 Hz, speech 300-3400 Hz, insect 3-10 kHz,
rain flatness 0.5-8 kHz) are transparent *screening indicators*, NOT validated
environmental-noise classifiers, because no standalone labeled wind/rain/insect/speech
benchmark dataset is available locally.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Conservative screening thresholds (documented, never tuned on final test partitions)
MIN_DURATION_SEC = 1.0
SHORT_WARN_SEC = 5.0
CLIP_ARTEFACT_RATIO = 0.01  # >=1% clipped samples => confirmed distortion/artefact
CLIP_CAUTION_RATIO = 0.001
SILENCE_ARTEFACT_RATIO = 0.90  # >=90% near-silent => unusable/silent artefact
SILENCE_CAUTION_RATIO = 0.50
LOW_SNR_CAUTION_DB = 6.0
LOW_PEAK_CAUTION = 0.08
WIND_CAUTION_RATIO = 0.45
INSECT_CAUTION_RATIO = 0.45
RAIN_FLATNESS_CAUTION = 0.45
SPEECH_BAND_CAUTION_RATIO = 0.70


def assess_audio_array(signal: np.ndarray, sample_rate_hz: int, frame_sec: float = 0.05) -> dict[str, Any]:
    """Compute reproducible acoustic quality & noise screening metrics from mono float waveform."""
    y = np.asarray(signal, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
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
            "rms_db": -120.0,
            "clipping_ratio": 0.0,
            "silence_ratio": 1.0,
            "snr_proxy_db": 0.0,
            "wind_energy_ratio": 0.0,
            "speech_band_ratio": 0.0,
            "insect_band_ratio": 0.0,
            "rain_flatness_proxy": 0.0,
            "quality_tier": "unusable",
            "technical_status": "corrupt_signal",
            "quality_flags": ["empty_or_too_short"],
            "environmental_noise_classification_validated": False,
        }

    abs_y = np.abs(y)
    peak = float(np.max(abs_y))
    rms = float(np.sqrt(np.mean(y * y)) + 1e-12)
    rms_db = float(20.0 * np.log10(rms))
    clipping_ratio = float(np.mean(abs_y >= 0.99))

    # Frame-level energy for silence & SNR proxy (p95 - p10 frame dB)
    hop = max(int(sr * frame_sec), 64)
    n_frames = max(n // hop, 1)
    usable_n = n_frames * hop
    if n >= hop:
        frames = y[:usable_n].reshape(n_frames, hop)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(frame_rms)
        silence_ratio = float(np.mean(frame_rms < 0.01))
        snr_proxy = float(max(0.0, np.quantile(frame_db, 0.95) - np.quantile(frame_db, 0.10)))
    else:
        silence_ratio = float(rms < 0.01)
        snr_proxy = 0.0

    # Spectral power density (single Hann-windowed rFFT over up to 30 s for speed & determinism)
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

    # Broadband spectral flatness proxy (500-8000 Hz)
    m_bb = (freqs >= 500.0) & (freqs < min(8000.0, sr * 0.5))
    if np.any(m_bb):
        bb = spec[m_bb] + 1e-18
        geo = float(np.exp(np.mean(np.log(bb))))
        ari = float(np.mean(bb))
        rain_flat = float(np.clip(geo / max(ari, 1e-18), 0.0, 1.0))
    else:
        rain_flat = 0.0

    flags: list[str] = []
    if dur < MIN_DURATION_SEC:
        flags.append("too_short_lt_1s")
    elif dur < SHORT_WARN_SEC:
        flags.append("short_clip_lt_5s")
    if clipping_ratio >= CLIP_ARTEFACT_RATIO:
        flags.append("severe_clipping_distortion")
    elif clipping_ratio >= CLIP_CAUTION_RATIO:
        flags.append("minor_clipping")
    if silence_ratio >= SILENCE_ARTEFACT_RATIO:
        flags.append("mostly_silent_signal")
    elif silence_ratio >= SILENCE_CAUTION_RATIO:
        flags.append("high_silence")
    if peak < LOW_PEAK_CAUTION:
        flags.append("low_peak_level")
    if snr_proxy < LOW_SNR_CAUTION_DB:
        flags.append("low_snr_proxy")
    if wind_ratio >= WIND_CAUTION_RATIO:
        flags.append("wind_proxy_low_freq_energy")
    if insect_ratio >= INSECT_CAUTION_RATIO:
        flags.append("insect_proxy_high_freq_energy")
    if rain_flat >= RAIN_FLATNESS_CAUTION:
        flags.append("rain_or_broadband_noise_proxy")
    if speech_ratio >= SPEECH_BAND_CAUTION_RATIO:
        flags.append("speech_band_concentration_proxy")

    # Technical status separates confirmed artefacts from caution/poor quality!
    if dur < MIN_DURATION_SEC or silence_ratio >= SILENCE_ARTEFACT_RATIO:
        tier = "unusable"
        tech = "corrupt_signal"
    elif clipping_ratio >= CLIP_ARTEFACT_RATIO:
        tier = "poor"
        tech = "confirmed_artefact"
    elif any(f in flags for f in ("low_snr_proxy", "wind_proxy_low_freq_energy", "rain_or_broadband_noise_proxy", "low_peak_level", "high_silence", "short_clip_lt_5s", "minor_clipping")):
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
        "rms_db": round(rms_db, 2),
        "clipping_ratio": round(clipping_ratio, 6),
        "silence_ratio": round(silence_ratio, 5),
        "snr_proxy_db": round(snr_proxy, 2),
        "wind_energy_ratio": round(wind_ratio, 4),
        "speech_band_ratio": round(speech_ratio, 4),
        "insect_band_ratio": round(insect_ratio, 4),
        "rain_flatness_proxy": round(rain_flat, 4),
        "quality_tier": tier,
        "technical_status": tech,
        "quality_flags": flags,
        "environmental_noise_classification_validated": False,
    }


def assess_audio_file(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    try:
        y, sr = sf.read(str(p), dtype="float32")
        return assess_audio_array(y, sr)
    except Exception as exc:
        return {
            "readable": False,
            "duration_sec": 0.0,
            "sample_rate_hz": 0,
            "peak_amplitude": 0.0,
            "rms_db": -120.0,
            "clipping_ratio": 0.0,
            "silence_ratio": 1.0,
            "snr_proxy_db": 0.0,
            "wind_energy_ratio": 0.0,
            "speech_band_ratio": 0.0,
            "insect_band_ratio": 0.0,
            "rain_flatness_proxy": 0.0,
            "quality_tier": "unusable",
            "technical_status": "corrupt_signal",
            "quality_flags": [f"decode_error:{type(exc).__name__}"],
            "environmental_noise_classification_validated": False,
        }
