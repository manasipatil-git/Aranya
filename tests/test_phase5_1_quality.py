"""Automated tests for ARANYA Phase 5.1 — Adaptive Audio Silence/Activity & BioCLIP 2 Blocker Safeguards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.falsification_engine.models import VERDICT_AMBIGUOUS, VERDICT_NOISE_OR_ARTEFACT
from src.quality_v3.audio_activity import assess_audio_activity_array
from src.quality_v3.degradation import apply_audio_clipping, quality_aware_verdict_status

REPO = Path(__file__).resolve().parent.parent
P5_1_DIR = REPO / "outputs" / "v3" / "p5_1"
SR = 16000


def _rng_floor(n: int, std: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, std, size=n).astype(np.float32)


def test_quiet_bird_recording_is_not_corrupted() -> None:
    """Quiet overall amplitude (-42 dBFS peak) with clear tone calls above noise floor."""
    y = _rng_floor(SR * 10, std=0.0002, seed=1)
    t = np.linspace(0, 1.5, int(SR * 1.5), endpoint=False, dtype=np.float32)
    call = 0.008 * np.sin(2.0 * np.pi * 2400.0 * t)
    for start_s in (1.0, 4.5, 7.5):
        s = int(start_s * SR)
        y[s : s + len(call)] += call
    q = assess_audio_activity_array(y, SR)
    assert q["quality_tier"] != "unusable"
    assert q["technical_status"] == "ok"
    assert q["peak_above_floor_db"] > 10.0
    assert q["legacy_abs_silence_ratio"] > 0.90  # proves legacy rule WOULD have failed!
    assert q["active_duration_sec"] >= 1.0


def test_sparse_bird_calls_are_not_corrupted() -> None:
    """Two brief 0.4 s calls inside a 15 s quiet recording."""
    y = _rng_floor(SR * 15, std=0.0003, seed=2)
    t = np.linspace(0, 0.4, int(SR * 0.4), endpoint=False, dtype=np.float32)
    burst = 0.12 * np.sin(2.0 * np.pi * 3200.0 * t)
    y[2 * SR : 2 * SR + len(burst)] += burst
    y[10 * SR : 10 * SR + len(burst)] += burst
    q = assess_audio_activity_array(y, SR)
    assert q["activity_profile"] == "sparse_valid_signal"
    assert q["quality_tier"] == "caution"
    assert q["technical_status"] == "ok"
    verdict, _ = quality_aware_verdict_status(q["technical_status"], q["quality_tier"])
    assert verdict != VERDICT_NOISE_OR_ARTEFACT


def test_long_natural_silence_with_one_real_call_is_preserved() -> None:
    """60 s quiet forest background containing a single 1.2 s clear bird call."""
    y = _rng_floor(SR * 60, std=0.0005, seed=3)
    t = np.linspace(0, 1.2, int(SR * 1.2), endpoint=False, dtype=np.float32)
    y[35 * SR : 35 * SR + len(t)] += 0.08 * np.sin(2.0 * np.pi * 1800.0 * t)
    q = assess_audio_activity_array(y, SR)
    assert q["quality_tier"] == "caution"
    assert q["technical_status"] == "ok"
    assert q["active_duration_sec"] >= 0.5


def test_genuine_empty_digital_silence_and_flat_hiss_are_corrupt() -> None:
    # Digital zeros
    zeros = np.zeros(SR * 5, dtype=np.float32)
    qz = assess_audio_activity_array(zeros, SR)
    assert qz["activity_profile"] == "digital_silence_empty"
    assert qz["quality_tier"] == "unusable"
    assert qz["technical_status"] == "corrupt_signal"
    vz, _ = quality_aware_verdict_status(qz["technical_status"], qz["quality_tier"])
    assert vz == VERDICT_NOISE_OR_ARTEFACT

    # Steady flat hiss (no acoustic events, peak_above_floor < 6 dB)
    hiss = _rng_floor(SR * 5, std=0.002, seed=4)
    qh = assess_audio_activity_array(hiss, SR)
    assert qh["activity_profile"] == "flat_noise_no_events"
    assert qh["quality_tier"] == "unusable"
    assert qh["technical_status"] == "corrupt_signal"


def test_too_short_and_severely_clipped_recordings_flagged() -> None:
    # Too short (< 1.0 s)
    short = 0.2 * np.sin(2.0 * np.pi * 1000.0 * np.linspace(0, 0.5, SR // 2, dtype=np.float32))
    qs = assess_audio_activity_array(short, SR)
    assert qs["quality_tier"] == "unusable"
    assert qs["technical_status"] == "corrupt_signal"

    # Severely clipped
    tone = 0.5 * np.sin(2.0 * np.pi * 1000.0 * np.linspace(0, 3.0, SR * 3, dtype=np.float32))
    clipped, _ = apply_audio_clipping(tone, clip_fraction_of_peak=0.10)
    qc = assess_audio_activity_array(clipped, SR)
    assert qc["activity_profile"] == "clipped_distorted"
    assert qc["quality_tier"] == "poor"
    assert qc["technical_status"] == "confirmed_artefact"
    vc, _ = quality_aware_verdict_status(qc["technical_status"], qc["quality_tier"])
    assert vc == VERDICT_NOISE_OR_ARTEFACT


def test_saved_phase5_1_outputs_and_honest_bioclip2_blocker() -> None:
    if not (P5_1_DIR / "audio_activity_comparison.json").is_file():
        pytest.skip("Run scripts/run_phase5_1_audio_activity.py first.")

    df = pd.read_csv(P5_1_DIR / "audio_quality_v5_1.csv")
    assert len(df) == 300
    assert (df["environmental_noise_classification_validated"] == False).all()  # noqa: E712

    cc = pd.read_csv(P5_1_DIR / "clean_controls_15_comparison.csv")
    assert len(cc) == 15
    assert (cc["new_technical_status"] == "corrupt_signal").sum() == 0

    blocker = json.loads((P5_1_DIR / "bioclip2_degradation_blocker.json").read_text(encoding="utf-8"))
    assert blocker["pinned_model_revision"] == "2957b322090f9cb17ae72c71981c7218a28d81e0"
    assert blocker["fabricated_metrics"] is False
    assert (REPO / blocker["ready_colab_runner"]).is_file()
    assert (REPO / blocker["ready_colab_guide"]).is_file()


def test_integrated_colab_bioclip2_degradation_deliverables() -> None:
    import hashlib

    colab_dir = P5_1_DIR / "bioclip2_colab"
    if not (colab_dir / "bioclip2_degradation_SHA256.txt").is_file():
        pytest.skip("Colab BioCLIP 2 deliverables not integrated.")

    # Verify all 3 deliverable hashes against manifest
    manifest_lines = [
        ln.strip() for ln in (colab_dir / "bioclip2_degradation_SHA256.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(manifest_lines) == 3
    for ln in manifest_lines:
        exp_h, fn = ln.split()
        act_h = hashlib.sha256((colab_dir / fn).read_bytes()).hexdigest().lower()
        assert act_h == exp_h.lower(), f"SHA-256 mismatch for {fn}"

    metrics = json.loads((colab_dir / "bioclip2_degradation_metrics.json").read_text(encoding="utf-8"))
    assert metrics["environment"]["gpu_name"] == "Tesla T4"
    assert metrics["model_revision"] == "2957b322090f9cb17ae72c71981c7218a28d81e0"
    assert metrics["bank_overlap_verified_zero"] is True
    assert metrics["frozen_thresholds"]["phase2_val_q10_proto_sim"] == 0.85655
    assert metrics["frozen_thresholds"]["phase3_youden_loso_nn_sim"] == 0.921625

    dc = metrics["dataset_counts"]
    assert dc["n_manifest_test_known"] == 240
    assert dc["n_manifest_held_out_unknown"] == 240
    assert dc["n_detected_known"] + dc["n_detected_unknown"] == 394
    assert dc["n_no_det_known"] + dc["n_no_det_unknown"] == 86

    preds = pd.read_csv(colab_dir / "bioclip2_degradation_predictions.csv")
    assert len(preds) == 394 * 13
    assert (preds[preds["degradation_type"] == "clean_control"]["is_synthetic"] == False).all()  # noqa: E712
    assert (preds[preds["degradation_type"] != "clean_control"]["is_synthetic"] == True).all()  # noqa: E712

    bank = np.load(REPO / "outputs" / "v2" / "banks" / "image_species_bank.npz", allow_pickle=False)
    bank_ids = {str(x) for x in bank["bank_obs_ids"]}
    assert len(set(preds["observation_id"].astype(str)) & bank_ids) == 0
