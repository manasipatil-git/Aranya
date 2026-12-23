"""Automated tests for ARANYA Phase 3: Label-Free, Open-Set Verdicts."""

from __future__ import annotations

import inspect
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.falsification_engine.models import (
    ALLOWED_VERDICTS,
    VERDICT_AMBIGUOUS,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
)
from src.falsification_engine.open_set_v2 import (
    LabelFreeObservationInput,
    ReferenceBankModel,
    calibrate_open_set_on_val_and_loso,
    compute_loso_bank_pseudo_unknown_scores,
    generate_label_free_verdict,
    score_queries_label_free,
)

REPO = Path(__file__).resolve().parent.parent
AUD_BANK = REPO / "outputs/v2/banks/audio_species_bank.npz"
IMG_BANK = REPO / "outputs/v2/banks/image_species_bank.npz"
P3_JSON = REPO / "outputs/v2/eval/open_set_phase3.json"
AUD_VERDICTS = REPO / "outputs/v2/open_set/audio_open_set_verdicts.csv"
IMG_VERDICTS = REPO / "outputs/v2/open_set/image_open_set_verdicts.csv"


class TestPhase3OpenSetV2(unittest.TestCase):
    def test_api_accepts_zero_label_parameters(self) -> None:
        obs_fields = set(LabelFreeObservationInput.__dataclass_fields__.keys())
        forbidden = {
            "true_label",
            "true_primary_label",
            "true_class",
            "dataset_label",
            "dataset_species_label",
            "matches_dataset_label",
            "is_held_out",
            "is_held_out_species",
            "is_held_out_class",
            "split",
        }
        self.assertEqual(len(obs_fields & forbidden), 0)
        sig_score = set(inspect.signature(score_queries_label_free).parameters.keys())
        self.assertEqual(sig_score, {"query_embeddings", "bank"})
        sig_cal = set(inspect.signature(calibrate_open_set_on_val_and_loso).parameters.keys())
        self.assertEqual(sig_cal, {"val_known_embeddings", "bank"})

    def test_label_free_scoring_determinism_and_all_four_verdict_gates(self) -> None:
        bank = ReferenceBankModel.from_npz(AUD_BANK, modality="audio")
        q_known = bank.prototypes[:1].copy()
        s1 = score_queries_label_free(q_known, bank)
        s2 = score_queries_label_free(q_known, bank)
        self.assertEqual(s1, s2)
        self.assertAlmostEqual(s1[0]["top1_proto_sim"], 1.0, places=5)

        # Gate 1: noise_or_artefact (no labels)
        v_noise = generate_label_free_verdict(
            LabelFreeObservationInput(
                observation_id="IMG:cct20:empty1",
                modality="image",
                signal_usable=False,
                is_non_biological_trigger=True,
                non_bio_reason="no_animal_detection",
                has_embedding=False,
            ),
            None,
            "top1_proto_sim",
            0.80,
        )
        self.assertEqual(v_noise.primary_verdict, VERDICT_NOISE_OR_ARTEFACT)

        # Gate 2: known_species (clean & above threshold)
        v_known = generate_label_free_verdict(
            LabelFreeObservationInput(
                observation_id="AUD:birdclef2024:q:1",
                modality="audio",
                signal_usable=True,
                has_embedding=True,
            ),
            s1[0],
            "top1_proto_sim",
            0.70,
        )
        self.assertEqual(v_known.primary_verdict, VERDICT_KNOWN_SPECIES)
        self.assertEqual(v_known.bank_status, "matched_known_bank")

        # Gate 3: ambiguous when unknown_to_bank lacks repeatability or cluster stability
        s_unk = dict(s1[0], top1_proto_sim=0.40)
        v_amb = generate_label_free_verdict(
            LabelFreeObservationInput(
                observation_id="AUD:birdclef2024:q:2",
                modality="audio",
                signal_usable=True,
                has_embedding=True,
                independent_repeat_count=1,
                cluster_stable=False,
            ),
            s_unk,
            "top1_proto_sim",
            0.70,
        )
        self.assertEqual(v_amb.primary_verdict, VERDICT_AMBIGUOUS)
        self.assertEqual(v_amb.bank_status, "unknown_to_bank")
        self.assertIn("unknown to our reference bank", v_amb.explanation.lower())

        # Gate 4: candidate_biological_pattern ONLY when repeatable + cluster stable + clean
        v_cand = generate_label_free_verdict(
            LabelFreeObservationInput(
                observation_id="AUD:birdclef2024:q:3",
                modality="audio",
                signal_usable=True,
                has_embedding=True,
                independent_repeat_count=3,
                cluster_stable=True,
            ),
            s_unk,
            "top1_proto_sim",
            0.70,
        )
        self.assertEqual(v_cand.primary_verdict, VERDICT_CANDIDATE_PATTERN)
        self.assertIn("NOT a confirmed new species", v_cand.explanation)
        self.assertIn("unknown to our reference bank", v_cand.explanation.lower())

        # Missing embedding -> ambiguous, never noise or candidate
        v_miss = generate_label_free_verdict(
            LabelFreeObservationInput(
                observation_id="IMG:cct20:crop_no_emb",
                modality="image",
                signal_usable=True,
                has_embedding=False,
            ),
            None,
            "top1_proto_sim",
            0.70,
        )
        self.assertEqual(v_miss.primary_verdict, VERDICT_AMBIGUOUS)

        # Validation issue -> never known_species or candidate_biological_pattern
        v_bad = generate_label_free_verdict(
            LabelFreeObservationInput(
                observation_id="AUD:birdclef2024:q:4",
                modality="audio",
                signal_usable=True,
                has_embedding=True,
                validation_issues=("bbox_invalid",),
            ),
            s1[0],
            "top1_proto_sim",
            0.70,
        )
        self.assertEqual(v_bad.primary_verdict, VERDICT_AMBIGUOUS)

    def test_loso_calibration_covers_all_bank_rows_and_excludes_held_out(self) -> None:
        for mod, bank_path, expected_ho in [
            ("audio", AUD_BANK, {"grejun2", "indpit1", "mawthr1", "rewbul", "tibfly3"}),
            ("image", IMG_BANK, {"cat", "raccoon"}),
        ]:
            bank = ReferenceBankModel.from_npz(bank_path, modality=mod)
            self.assertEqual(len(set(bank.class_names) & expected_ho), 0)
            loso = compute_loso_bank_pseudo_unknown_scores(bank)
            self.assertEqual(len(loso["top1_proto_sim"]), len(bank.bank_labels))
            self.assertTrue(np.all(np.isfinite(loso["top1_proto_sim"])))
            self.assertTrue(np.all(np.isfinite(loso["top1_zscore"])))

    def test_saved_phase3_outputs_integrity_and_zero_cross_modal_links(self) -> None:
        data = json.loads(P3_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["cross_modal_links"], 0)
        for mod, csv_path in [("audio", AUD_VERDICTS), ("image", IMG_VERDICTS)]:
            rep = data[mod]
            self.assertFalse(rep["calibration"]["uses_test_or_held_out"])
            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), rep["n_test_known"] + rep["n_test_held_out"])
            self.assertTrue(set(df["primary_verdict"]).issubset(set(ALLOWED_VERDICTS)))
            for exp in df["explanation"].astype(str):
                cleaned = exp.lower().replace("not a confirmed new species", "")
                self.assertNotIn("confirmed new species", cleaned)
                self.assertNotIn("unknown to science", cleaned)
            # Check CI bounds are properly ordered
            sel_m = rep["selected_operating_point"]["test_metrics"]
            lo, hi = sel_m["auroc_ci95"]
            self.assertLessEqual(lo, sel_m["auroc"])
            self.assertGreaterEqual(hi, sel_m["auroc"])


if __name__ == "__main__":
    unittest.main()
