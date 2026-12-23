"""Automated tests for ARANYA Phase 4 Discovery & Candidate Biological Patterns (Workstream 6)."""

from __future__ import annotations

import inspect
import json
import unittest
from pathlib import Path

import numpy as np

from src.discovery_v3.cluster_falsification import (
    ClusterObservation,
    evaluate_clusters_and_outliers,
    evaluate_one_cluster,
)
from src.discovery_v3.clustering import (
    compute_resampling_stability,
    run_hdbscan_cosine,
    run_parameter_sensitivity,
)
from src.falsification_engine.models import (
    ALLOWED_VERDICTS,
    VERDICT_AMBIGUOUS,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
)

REPO = Path(__file__).resolve().parent.parent


def _mk_obs(
    obs_id: str,
    modality: str = "audio",
    source_id: str = "s1",
    event_id: str = "e1",
    bank_status: str = "unknown_to_bank",
    usable: bool = True,
    artefact: bool = False,
    capture_hour: int | None = None,
    is_synthetic: bool = False,
    validation_issues: tuple[str, ...] = (),
) -> ClusterObservation:
    return ClusterObservation(
        observation_id=obs_id,
        modality=modality,
        source_id=source_id,
        event_id=event_id,
        bank_status=bank_status,
        technical_status="ok" if usable else "confirmed_artefact",
        is_usable_biological=usable,
        is_artefact_or_non_bio=artefact,
        capture_hour=capture_hour,
        validation_issues=validation_issues,
        is_synthetic=is_synthetic,
    )


class TestPhase4Discovery(unittest.TestCase):
    def test_clustering_api_accepts_zero_labels(self) -> None:
        for fn in [run_hdbscan_cosine, run_parameter_sensitivity, compute_resampling_stability]:
            params = set(inspect.signature(fn).parameters.keys())
            self.assertEqual(params & {"labels", "y", "true_labels", "species", "dataset_label"}, set())
        obs_fields = set(ClusterObservation.__dataclass_fields__.keys())
        self.assertEqual(obs_fields & {"true_label", "species", "dataset_label", "is_held_out"}, set())

    def test_single_observation_and_outlier_cannot_become_candidate(self) -> None:
        stable = {"persistence_jaccard_mean": 0.95, "membership_consistency_mean": 0.95, "n_resamples_evaluated": 25, "is_stable": True}
        r_one = evaluate_one_cluster(0, [_mk_obs("AUD:x:1", source_id="a1")], stable)
        self.assertNotEqual(r_one.primary_verdict, VERDICT_CANDIDATE_PATTERN)
        self.assertEqual(r_one.primary_verdict, VERDICT_AMBIGUOUS)

        r_noise = evaluate_one_cluster(
            -1,
            [_mk_obs(f"AUD:x:{i}", source_id=f"a{i}", event_id=f"e{i}") for i in range(5)],
            stable,
        )
        self.assertNotEqual(r_noise.primary_verdict, VERDICT_CANDIDATE_PATTERN)
        self.assertEqual(r_noise.primary_verdict, VERDICT_AMBIGUOUS)

    def test_single_source_cluster_rejected(self) -> None:
        stable = {"persistence_jaccard_mean": 0.92, "membership_consistency_mean": 0.90, "n_resamples_evaluated": 25, "is_stable": True}
        members = [_mk_obs(f"IMG:cam:{i}", modality="image", source_id="cam_42", event_id=f"seq_{i}") for i in range(4)]
        rec = evaluate_one_cluster(0, members, stable)
        self.assertNotEqual(rec.primary_verdict, VERDICT_CANDIDATE_PATTERN)
        self.assertIn("single_source_cluster", rec.artefact_flags)
        self.assertIn("min_independent_sources", rec.failed_gates)

    def test_unstable_cluster_cannot_become_candidate(self) -> None:
        unstable = {"persistence_jaccard_mean": 0.35, "membership_consistency_mean": 0.40, "n_resamples_evaluated": 25, "is_stable": False}
        members = [_mk_obs(f"AUD:x:{i}", source_id=f"s{i}", event_id=f"e{i}") for i in range(4)]
        rec = evaluate_one_cluster(0, members, unstable)
        self.assertNotEqual(rec.primary_verdict, VERDICT_CANDIDATE_PATTERN)
        self.assertIn("stable_cluster", rec.failed_gates)

    def test_artefact_dominated_and_narrow_time_window_rejected(self) -> None:
        stable = {"persistence_jaccard_mean": 0.95, "membership_consistency_mean": 0.95, "n_resamples_evaluated": 25, "is_stable": True}
        art_members = [_mk_obs(f"AUD:a:{i}", source_id=f"s{i}", usable=False, artefact=True) for i in range(4)]
        r_art = evaluate_one_cluster(0, art_members, stable)
        self.assertEqual(r_art.primary_verdict, VERDICT_NOISE_OR_ARTEFACT)

        # Narrow 2-hour window across 4 cameras -> glare/schedule artefact caution prevents candidate!
        glare_members = [_mk_obs(f"IMG:g:{i}", modality="image", source_id=f"c{i}", event_id=f"e{i}", capture_hour=14) for i in range(4)]
        r_glare = evaluate_one_cluster(1, glare_members, stable)
        self.assertNotEqual(r_glare.primary_verdict, VERDICT_CANDIDATE_PATTERN)
        self.assertIn("no_artefact_explanation", r_glare.failed_gates)

    def test_three_independent_sources_and_controlled_fixture_reach_candidate(self) -> None:
        """End-to-end test through real clustering + stability + 7-gate falsification pipeline."""
        rng = np.random.default_rng(7)
        base_a = rng.normal(size=32).astype(np.float32)
        base_a /= np.linalg.norm(base_a)
        base_b = rng.normal(size=32).astype(np.float32)
        base_b -= np.dot(base_b, base_a) * base_a
        base_b /= np.linalg.norm(base_b)

        # Build two very tight, well-separated clusters (6 points each) across distinct sources
        vecs = []
        obs = []
        for i in range(6):
            v = base_a + 0.03 * rng.normal(size=32).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append(v)
            obs.append(_mk_obs(f"AUD:ctrlA:{i}", source_id=f"auth_{i % 3}|loc_{i % 3}", event_id=f"evtA_{i}", bank_status="unknown_to_bank"))
        for i in range(6):
            v = base_b + 0.03 * rng.normal(size=32).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append(v)
            obs.append(_mk_obs(f"AUD:ctrlB:{i}", source_id=f"auth_{i % 3}|loc_{i % 3}", event_id=f"evtB_{i}", bank_status="matched_known_bank"))

        mat = np.vstack(vecs).astype(np.float32)
        res = run_hdbscan_cosine(mat, min_cluster_size=3, min_samples=2)
        self.assertEqual(res.n_clusters, 2)
        stab = compute_resampling_stability(mat, res, n_resamples=25, subsample_fraction=0.80, seed=42)
        records, n_excl = evaluate_clusters_and_outliers(obs, res.labels.tolist(), stab["per_cluster"])
        self.assertEqual(n_excl, 0)
        verdicts = {r.primary_verdict for r in records}
        self.assertIn(VERDICT_CANDIDATE_PATTERN, verdicts)
        self.assertIn(VERDICT_KNOWN_SPECIES, verdicts)
        cand = next(r for r in records if r.primary_verdict == VERDICT_CANDIDATE_PATTERN)
        self.assertGreaterEqual(cand.n_independent_sources, 3)
        self.assertTrue(all(cand.gates.values()))
        self.assertIn("NOT a confirmed new species", cand.rationale)

    def test_synthetic_observations_excluded_from_real_ledger(self) -> None:
        obs = [_mk_obs(f"AUD:r:{i}", source_id=f"s{i}", is_synthetic=(i == 0)) for i in range(4)]
        with self.assertRaises(ValueError):
            evaluate_one_cluster(0, obs, None)
        records, n_excl = evaluate_clusters_and_outliers(obs, [0, 0, 0, 0], {})
        self.assertEqual(n_excl, 1)
        self.assertEqual(records[0].cluster_size, 3)

    def test_saved_phase4_outputs_independence_and_verdict_validity(self) -> None:
        summ_path = REPO / "outputs/v3/p4/phase4_execution_summary.json"
        fals_path = REPO / "outputs/v3/p4/cluster_falsification_report.json"
        self.assertTrue(summ_path.is_file())
        summ = json.loads(summ_path.read_text(encoding="utf-8"))
        self.assertEqual(summ["cross_modal_links"], 0)
        self.assertEqual(summ["synthetic_excluded_audio"], 0)
        self.assertEqual(summ["synthetic_excluded_image"], 0)

        fals = json.loads(fals_path.read_text(encoding="utf-8"))
        for rec in fals["audio_clusters"] + fals["image_clusters"]:
            self.assertIn(rec["primary_verdict"], ALLOWED_VERDICTS)
            cleaned = rec["rationale"].lower().replace("not a confirmed new species", "")
            self.assertNotIn("confirmed new species", cleaned)


if __name__ == "__main__":
    unittest.main()
