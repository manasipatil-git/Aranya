"""Automated tests for all 6 ARANYA falsification tests and edge cases."""

from __future__ import annotations

import unittest

from src.falsification_engine.falsification_tests import (
    run_all_falsification_tests,
    test_cluster_stability as _eval_cluster_stability,
    test_ecological_plausibility as _eval_ecological_plausibility,
    test_known_species as _eval_known_species,
    test_noise_and_artefact as _eval_noise_and_artefact,
    test_repeatability as _eval_repeatability,
    test_signal_quality as _eval_signal_quality,
)
from src.falsification_engine.models import (
    ALLOWED_TEST_STATUSES,
    STATUS_FAILED,
    STATUS_INCONCLUSIVE,
    STATUS_NOT_AVAILABLE,
    STATUS_PASSED,
    EvidenceRecord,
)


def _audio_record(**overrides) -> EvidenceRecord:
    base = EvidenceRecord(
        observation_id="AUD:birdclef2024:testsp:XC1",
        modality="audio",
        source_dataset="birdclef-2024",
        source_filename="testsp/XC1.ogg",
        dataset_context={
            "dataset_label": "Testus sp.",
            "dataset_common_name": "Test Bird",
            "location": {"latitude": 11.4, "longitude": 76.7, "location_id": None},
            "capture_timestamp": None,
        },
        quality_evidence={
            "audio_technically_usable": True,
            "readable": True,
            "sample_rate_hz": 32000,
            "channels": 1,
            "duration_sec": 12.0,
            "silence_ratio": 0.02,
            "peak_amplitude": 0.5,
            "is_clipped": False,
            "is_mostly_silent": False,
            "audio_quality_flags": "ok",
            "error": None,
        },
        model_predictions={
            "classifier_name": "BirdNET-v2.4-fp16-litert",
            "predicted_common_name": "Test Bird",
            "predicted_scientific_name": "Testus sp.",
            "confidence": 0.92,
            "matches_dataset_label": True,
            "processing_status": "ok",
            "n_detections": 5,
        },
        embedding_evidence={
            "embedding_model": "BirdNET-v2.4-fp16-litert-fallback",
            "is_perch": False,
            "nearest_neighbor_similarity": 0.65,
            "known_species_similarity": None,
        },
        clustering_and_stability={
            "algorithm": "HDBSCAN",
            "cluster_id": 0,
            "is_outlier": False,
            "cluster_stability_flag": "stable_cluster",
            "sensitivity_consistent": True,
            "sensitivity_runs": 4,
        },
        repeatability_evidence={
            "status": "untested_single_recording_per_species",
            "n_same_species_or_pattern_obs": 1,
            "repeatable": None,
        },
        noise_and_artefact_evidence={
            "possible_noise_or_artefact": False,
            "artefact_notes": "none",
        },
    )
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


def _image_record(**overrides) -> EvidenceRecord:
    base = EvidenceRecord(
        observation_id="CROP:cct20:img1:det0",
        modality="image",
        source_dataset="cct20",
        source_filename="data/images/crops/img1_det0.jpg",
        dataset_context={
            "dataset_label": "bobcat",
            "dataset_common_name": "bobcat",
            "location": {"latitude": None, "longitude": None, "location_id": "43"},
            "capture_timestamp": "2013-10-04 13:31:53",
        },
        quality_evidence={
            "image_detection_category": "animal",
            "image_detection_confidence": 0.85,
            "bbox_valid": True,
            "image_width": 2048,
            "image_height": 1494,
            "crop_exists_on_disk": True,
            "error": None,
        },
        model_predictions={
            "classifier_name": "MegaDetector-V6-MDV6-yolov9-c",
            "processing_status": "ok",
            "predicted_common_name": None,
            "confidence": None,
        },
        embedding_evidence={"embedding_model": None, "nearest_neighbor_similarity": None},
        clustering_and_stability={"algorithm": None, "cluster_id": None, "is_outlier": None},
        repeatability_evidence={"status": "not_available", "n_same_species_or_pattern_obs": 1, "repeatable": None},
        noise_and_artefact_evidence={"possible_noise_or_artefact": False, "artefact_notes": "none"},
    )
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


class TestFalsificationTests(unittest.TestCase):
    def test_all_statuses_are_canonical(self) -> None:
        results = run_all_falsification_tests(_audio_record())
        self.assertEqual(len(results), 6)
        for r in results:
            self.assertIn(r.status, ALLOWED_TEST_STATUSES)

    def test_missing_birdnet_prediction(self) -> None:
        rec = _audio_record(
            model_predictions={
                "classifier_name": "BirdNET-v2.4-fp16-litert",
                "predicted_common_name": None,
                "predicted_scientific_name": None,
                "confidence": 0.0,
                "matches_dataset_label": False,
                "processing_status": "no_detection_above_threshold",
            }
        )
        res = _eval_known_species(rec)
        self.assertEqual(res.status, STATUS_INCONCLUSIVE)

    def test_low_confidence_birdnet_prediction(self) -> None:
        rec = _audio_record(
            model_predictions={
                "classifier_name": "BirdNET-v2.4-fp16-litert",
                "predicted_common_name": "Test Bird",
                "predicted_scientific_name": "Testus sp.",
                "confidence": 0.18,
                "matches_dataset_label": True,
                "processing_status": "ok",
            }
        )
        res = _eval_known_species(rec)
        self.assertEqual(res.status, STATUS_INCONCLUSIVE)

    def test_contradictory_birdnet_prediction(self) -> None:
        rec = _audio_record(
            model_predictions={
                "classifier_name": "BirdNET-v2.4-fp16-litert",
                "predicted_common_name": "Water Rail",
                "predicted_scientific_name": "Rallus aquaticus",
                "confidence": 0.71,
                "matches_dataset_label": False,
                "processing_status": "ok",
            }
        )
        res = _eval_known_species(rec)
        self.assertEqual(res.status, STATUS_INCONCLUSIVE)
        self.assertIn("Contradiction", res.explanation)

    def test_no_image_detection_on_animal_label_vs_empty_label(self) -> None:
        rec_missed = _image_record(
            dataset_context={"dataset_label": "skunk", "location": {}, "capture_timestamp": None},
            quality_evidence={"image_detection_category": "empty", "image_detection_confidence": 0.0},
            model_predictions={"processing_status": "no_detection"},
        )
        self.assertEqual(_eval_signal_quality(rec_missed).status, STATUS_FAILED)
        self.assertEqual(_eval_noise_and_artefact(rec_missed).status, STATUS_INCONCLUSIVE)

        rec_empty = _image_record(
            dataset_context={"dataset_label": "empty", "location": {}, "capture_timestamp": None},
            quality_evidence={"image_detection_category": "empty", "image_detection_confidence": 0.0},
            model_predictions={"processing_status": "no_detection"},
        )
        self.assertEqual(_eval_noise_and_artefact(rec_empty).status, STATUS_FAILED)

    def test_low_confidence_animal_detection_and_empty_contradiction(self) -> None:
        rec = _image_record(
            dataset_context={"dataset_label": "empty", "location": {"location_id": "96"}, "capture_timestamp": "2013-01-01"},
            quality_evidence={"image_detection_category": "animal", "image_detection_confidence": 0.3051, "bbox_valid": True},
        )
        self.assertEqual(_eval_signal_quality(rec).status, STATUS_INCONCLUSIVE)
        self.assertEqual(_eval_noise_and_artefact(rec).status, STATUS_INCONCLUSIVE)
        self.assertEqual(_eval_known_species(rec).status, STATUS_NOT_AVAILABLE)

    def test_repeatability_unavailable_never_failed(self) -> None:
        rec = _audio_record()
        res = _eval_repeatability(rec)
        self.assertEqual(res.status, STATUS_NOT_AVAILABLE)
        self.assertNotEqual(res.status, STATUS_FAILED)

    def test_hdbscan_outlier_inconclusive_not_failed(self) -> None:
        rec = _audio_record(
            clustering_and_stability={
                "algorithm": "HDBSCAN",
                "cluster_id": -1,
                "is_outlier": True,
                "cluster_stability_flag": "both_outlier",
                "sensitivity_consistent": True,
                "sensitivity_runs": 4,
            }
        )
        res = _eval_cluster_stability(rec)
        self.assertEqual(res.status, STATUS_INCONCLUSIVE)

    def test_ecological_missing_metadata(self) -> None:
        rec = _audio_record(
            dataset_context={"location": {"latitude": None, "longitude": None}, "capture_timestamp": None}
        )
        self.assertEqual(_eval_ecological_plausibility(rec).status, STATUS_NOT_AVAILABLE)


if __name__ == "__main__":
    unittest.main()
