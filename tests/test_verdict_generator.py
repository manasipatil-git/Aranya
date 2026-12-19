"""Automated tests for ARANYA Verdict Generator and Investigation Queue."""

from __future__ import annotations

import unittest

from src.falsification_engine.evidence_collector import collect_project_evidence
from src.falsification_engine.falsification_tests import run_all_falsification_tests
from src.falsification_engine.models import (
    ALLOWED_VERDICTS,
    STATUS_FAILED,
    STATUS_INCONCLUSIVE,
    STATUS_NOT_AVAILABLE,
    STATUS_PASSED,
    VERDICT_AMBIGUOUS,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
    EvidenceRecord,
    FalsificationTestResult,
)
from src.falsification_engine.verdict_generator import build_investigation_queue, generate_verdict


def _make_tests(overrides: dict[str, str]) -> list[FalsificationTestResult]:
    defaults = {
        "signal_quality": STATUS_PASSED,
        "known_species": STATUS_PASSED,
        "noise_and_artefact": STATUS_PASSED,
        "repeatability": STATUS_NOT_AVAILABLE,
        "cluster_stability": STATUS_PASSED,
        "ecological_plausibility": STATUS_INCONCLUSIVE,
    }
    defaults.update(overrides)
    return [
        FalsificationTestResult(test_name=k, status=v, evidence_examined={}, explanation=f"{k}:{v}")
        for k, v in defaults.items()
    ]


class TestVerdictGenerator(unittest.TestCase):
    def test_hdbscan_outlier_with_high_conf_known_species_stays_known(self) -> None:
        rec = EvidenceRecord(
            observation_id="AUD:birdclef2024:gryfra:XC406118",
            modality="audio",
            source_dataset="birdclef-2024",
            source_filename="gryfra/XC406118.ogg",
            dataset_context={"dataset_common_name": "Gray Francolin"},
            model_predictions={"predicted_common_name": "Gray Francolin", "confidence": 0.9807},
            clustering_and_stability={"is_outlier": True, "cluster_id": -1},
            embedding_evidence={"nearest_neighbor_similarity": 0.6020},
        )
        tests = _make_tests({"known_species": STATUS_PASSED, "cluster_stability": STATUS_INCONCLUSIVE})
        verdict = generate_verdict(rec, tests)
        self.assertEqual(verdict.primary_verdict, VERDICT_KNOWN_SPECIES)
        self.assertIn("outlier", verdict.explanation.lower())

    def test_candidate_biological_pattern_requires_all_gates_and_never_claims_new_species(self) -> None:
        rec = EvidenceRecord(
            observation_id="AUD:birdclef2024:unusual:XC999999",
            modality="audio",
            source_dataset="birdclef-2024",
            source_filename="unusual/XC999999.ogg",
            dataset_context={"dataset_common_name": "Unusual Call"},
        )
        tests = _make_tests(
            {
                "signal_quality": STATUS_PASSED,
                "noise_and_artefact": STATUS_PASSED,
                "known_species": STATUS_FAILED,
                "repeatability": STATUS_PASSED,
                "cluster_stability": STATUS_PASSED,
            }
        )
        verdict = generate_verdict(rec, tests)
        self.assertEqual(verdict.primary_verdict, VERDICT_CANDIDATE_PATTERN)
        self.assertIn("NOT a confirmed new species", verdict.explanation)

        # If repeatability is unavailable, must stay ambiguous (NOT candidate, NOT failed!)
        tests_no_rep = _make_tests(
            {
                "signal_quality": STATUS_PASSED,
                "noise_and_artefact": STATUS_PASSED,
                "known_species": STATUS_FAILED,
                "repeatability": STATUS_NOT_AVAILABLE,
                "cluster_stability": STATUS_PASSED,
            }
        )
        v2 = generate_verdict(rec, tests_no_rep)
        self.assertEqual(v2.primary_verdict, VERDICT_AMBIGUOUS)

    def test_non_wildlife_image_becomes_noise_or_artefact(self) -> None:
        rec = EvidenceRecord(
            observation_id="DET:cct20:car1:det0",
            modality="image",
            source_dataset="cct20",
            source_filename="car1.jpg",
            dataset_context={"dataset_label": "car"},
            quality_evidence={"image_detection_category": "vehicle", "image_detection_confidence": 0.8367},
        )
        tests = _make_tests({"noise_and_artefact": STATUS_FAILED, "known_species": STATUS_NOT_AVAILABLE})
        verdict = generate_verdict(rec, tests)
        self.assertEqual(verdict.primary_verdict, VERDICT_NOISE_OR_ARTEFACT)

    def test_validation_issue_downgrades_known_species_to_ambiguous(self) -> None:
        rec = EvidenceRecord(
            observation_id="AUD:birdclef2024:bad:XC1",
            modality="audio",
            source_dataset="birdclef-2024",
            source_filename="bad/XC1.ogg",
            dataset_context={"dataset_common_name": "Test"},
            model_predictions={"predicted_common_name": "Test", "confidence": 0.99},
            validation_issues=["embedding_row_out_of_bounds:99"],
        )
        verdict = generate_verdict(rec, _make_tests({}))
        self.assertEqual(verdict.primary_verdict, VERDICT_AMBIGUOUS)
        self.assertIn("validation issues", verdict.explanation.lower())

    def test_end_to_end_real_data_verdicts_and_queue(self) -> None:
        records, status = collect_project_evidence(".")
        verdicts = [generate_verdict(r, run_all_falsification_tests(r)) for r in records]
        self.assertEqual(len(verdicts), 48)
        for v in verdicts:
            self.assertIn(v.primary_verdict, ALLOWED_VERDICTS)
            self.assertNotIn("confirmed new species", v.explanation.lower().replace("not a confirmed new species", ""))
            # Ensure zero fabricated composite confidence attributes exist
            self.assertFalse(hasattr(v, "confidence_score"))
            self.assertFalse(hasattr(v, "verdict_score"))

        queue = build_investigation_queue(verdicts)
        self.assertEqual(len(queue), 48)
        self.assertEqual([q.priority_rank for q in queue], list(range(1, 49)))
        self.assertEqual(queue[0].investigation_priority, "high")
        self.assertEqual(status["cross_modal_links"], 0)


if __name__ == "__main__":
    unittest.main()
