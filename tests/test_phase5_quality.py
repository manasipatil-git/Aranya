"""Automated tests for ARANYA Phase 5 — Environmental Noise & Image Quality."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.falsification_engine.models import (
    ALLOWED_VERDICTS,
    VERDICT_AMBIGUOUS,
    VERDICT_NOISE_OR_ARTEFACT,
)
from src.quality_v3 import (
    add_audio_noise_snr,
    apply_audio_clipping,
    apply_image_blur,
    apply_image_brightness,
    apply_image_downsample,
    apply_image_obstruction,
    assert_bank_and_calibration_eligible,
    assess_audio_array,
    assess_image_array,
    quality_aware_verdict_status,
)

REPO = Path(__file__).resolve().parent.parent
P5_DIR = REPO / "outputs" / "v3" / "p5"


def test_noise_only_and_severe_clipping_audio_can_be_noise_or_artefact() -> None:
    # 1. Pure silence (objective corrupt_signal)
    silent = np.zeros(16000 * 3, dtype=np.float32)
    q_sil = assess_audio_array(silent, 16000)
    verdict, tech = quality_aware_verdict_status(q_sil["technical_status"], q_sil["quality_tier"])
    assert q_sil["quality_tier"] == "unusable"
    assert tech == "corrupt_signal"
    assert verdict == VERDICT_NOISE_OR_ARTEFACT

    # 2. Severely clipped waveform (objective confirmed_artefact)
    t = np.linspace(0, 3.0, 16000 * 3, endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    clipped, meta = apply_audio_clipping(tone, clip_fraction_of_peak=0.10)
    assert meta["is_synthetic"] is True
    q_clip = assess_audio_array(clipped, 16000)
    verdict_c, tech_c = quality_aware_verdict_status(q_clip["technical_status"], q_clip["quality_tier"])
    assert "severe_clipping_distortion" in q_clip["quality_flags"]
    assert tech_c == "confirmed_artefact"
    assert verdict_c == VERDICT_NOISE_OR_ARTEFACT

    # 3. Explicit evidence of noise-only audio
    verdict_n, _ = quality_aware_verdict_status("ok", "caution", is_noise_only_evidence=True)
    assert verdict_n == VERDICT_NOISE_OR_ARTEFACT


def test_poor_quality_audio_is_ambiguous_not_automatically_noise() -> None:
    verdict, tech = quality_aware_verdict_status(technical_status="ok", quality_tier="poor", is_noise_only_evidence=False)
    assert verdict == VERDICT_AMBIGUOUS
    assert verdict != VERDICT_NOISE_OR_ARTEFACT
    assert tech == "ok"


def test_blurred_and_low_res_images_trigger_quality_warnings() -> None:
    rng = np.random.default_rng(7)
    sharp = rng.integers(0, 256, size=(240, 240, 3), dtype=np.uint8)
    q_sharp = assess_image_array(sharp)

    blurred, bmeta = apply_image_blur(sharp, radius=6.0)
    assert bmeta["is_synthetic"] is True
    q_blur = assess_image_array(blurred)
    assert q_blur["laplacian_variance"] < q_sharp["laplacian_variance"]
    assert "severe_defocus_blur" in q_blur["quality_flags"]
    assert q_blur["technical_status"] == "low_quality_image"
    verdict_b, _ = quality_aware_verdict_status(q_blur["technical_status"], q_blur["quality_tier"])
    assert verdict_b == VERDICT_AMBIGUOUS

    dark, dmeta = apply_image_brightness(sharp, factor=0.10)
    assert dmeta["is_synthetic"] is True
    q_dark = assess_image_array(dark)
    assert "underexposed_dark" in q_dark["quality_flags"]

    small, smeta = apply_image_downsample(sharp, scale=0.25)
    assert smeta["is_synthetic"] is True
    q_small = assess_image_array(small)
    assert "low_resolution" in q_small["quality_flags"]


def test_obstructed_animal_is_ambiguous_not_noise() -> None:
    rng = np.random.default_rng(11)
    img = rng.integers(40, 220, size=(200, 200, 3), dtype=np.uint8)
    occ, ometa = apply_image_obstruction(img, width_fraction=0.50)
    assert ometa["is_synthetic"] is True
    q = assess_image_array(occ, is_obstructed_flag=True)
    assert q["technical_status"] == "obstructed_animal"
    assert "possible_obstruction_or_low_contrast" in q["quality_flags"]
    verdict, _ = quality_aware_verdict_status(q["technical_status"], q["quality_tier"])
    assert verdict == VERDICT_AMBIGUOUS
    assert verdict != VERDICT_NOISE_OR_ARTEFACT


def test_synthetic_and_poor_quality_blocked_from_banks_and_calibration() -> None:
    with pytest.raises(ValueError, match="Synthetic observation forbidden"):
        assert_bank_and_calibration_eligible([{"observation_id": "AUD:syn:1", "is_synthetic": True, "quality_tier": "clean"}])

    with pytest.raises(ValueError, match="Poor/unusable observation forbidden"):
        assert_bank_and_calibration_eligible([{"observation_id": "IMG:poor:1", "is_synthetic": False, "quality_tier": "poor"}])

    with pytest.raises(ValueError, match="Poor/unusable observation forbidden"):
        assert_bank_and_calibration_eligible([{"observation_id": "AUD:bad:1", "is_synthetic": False, "quality_tier": "unusable"}])

    # Valid real clean observation passes
    assert_bank_and_calibration_eligible([{"observation_id": "AUD:real:1", "is_synthetic": False, "quality_tier": "clean"}])


def test_quality_flags_never_fabricate_species_predictions() -> None:
    t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
    sig = 0.2 * np.sin(2.0 * np.pi * 1500.0 * t)
    noisy, nmeta = add_audio_noise_snr(sig, snr_db=-5.0, seed=42)
    assert nmeta["is_synthetic"] is True
    q_a = assess_audio_array(noisy, 16000)
    assert q_a["environmental_noise_classification_validated"] is False
    assert "species" not in " ".join(q_a.keys()).lower()

    img = np.full((180, 180, 3), 120, dtype=np.uint8)
    q_i = assess_image_array(img)
    assert "species" not in " ".join(q_i.keys()).lower()


def test_saved_phase5_outputs_integrity_and_isolation() -> None:
    if not (P5_DIR / "end_to_end_metrics.json").is_file():
        pytest.skip("Run scripts/run_phase5_quality.py first.")

    # Audio quality CSV
    aq = pd.read_csv(P5_DIR / "audio_quality_v3.csv")
    assert len(aq) == 300
    assert (aq["is_synthetic"] == False).all()  # noqa: E712
    assert (aq["environmental_noise_classification_validated"] == False).all()  # noqa: E712

    # Image quality CSV
    iq = pd.read_csv(P5_DIR / "image_quality_v3.csv")
    assert (iq["asset_type"] == "raw_frame").sum() == 25
    assert (iq["asset_type"] == "animal_crop").sum() == 20
    assert (iq["is_synthetic"] == False).all()  # noqa: E712

    # Audio degradation CSV — all degraded rows marked is_synthetic=True, canonical verdicts only
    ad = pd.read_csv(P5_DIR / "audio_degradation_results.csv")
    deg_a = ad[ad["degradation_type"] != "clean_control"]
    assert len(deg_a) == 90
    assert (deg_a["is_synthetic"] == True).all()  # noqa: E712
    assert set(ad["final_verdict"].unique()).issubset(set(ALLOWED_VERDICTS))

    # Image degradation CSV — all degraded rows marked is_synthetic=True
    im_d = pd.read_csv(P5_DIR / "image_degradation_results.csv")
    deg_i = im_d[im_d["degradation_type"] != "clean_control"]
    assert len(deg_i) == 240
    assert (deg_i["is_synthetic"] == True).all()  # noqa: E712
    assert (im_d["quality_verdict_gate"] != VERDICT_NOISE_OR_ARTEFACT).all()

    # End-to-end metrics never hide detector misses
    e2e = json.loads((P5_DIR / "end_to_end_metrics.json").read_text(encoding="utf-8"))
    od = e2e["image"]["overall_detection"]
    assert od["total_images"] == 1440
    assert od["detected_ok"] == 1187
    assert od["no_animal_detection"] == 253
    cs = e2e["image"]["closed_set_recognition"]
    assert cs["accuracy_end_to_end_including_misses"] < cs["accuracy_conditional_on_detection"]

    # BioCLIP 2 degradation honestly gated (not fabricated)
    deg_json = json.loads((P5_DIR / "degradation_experiments.json").read_text(encoding="utf-8"))
    assert deg_json["image"]["bioclip2_degraded_inference_status"] == "blocked_insufficient_local_ram"
