"""Automated tests for ARANYA Phase 3.1 Scientific Acceptance & Integration Audit."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.falsification_engine.models import VERDICT_AMBIGUOUS, VERDICT_NOISE_OR_ARTEFACT
from src.falsification_engine.open_set_v2 import (
    LabelFreeObservationInput,
    ReferenceBankModel,
    generate_label_free_verdict,
    score_single_leave_self_out,
)

REPO = Path(__file__).resolve().parent.parent
P3_JSON = REPO / "outputs/v2/eval/open_set_phase3.json"
INT_CSV = REPO / "outputs/v2/open_set/baseline_48_open_set_verdicts.csv"
INT_JSON = REPO / "outputs/v2/open_set/integration_status.json"


class TestPhase31Audit(unittest.TestCase):
    def test_empty_miss_obstructed_lowq_never_become_noise_or_artefact(self) -> None:
        cases = [
            ("empty_unconfirmed", "No visual object confirmed; unverified blank frame."),
            ("detector_no_detection", "MegaDetector missed animal above conf=0.20."),
            ("obstructed_animal", "Animal partially occluded by vegetation."),
            ("low_quality_image", "Motion blur and heavy night-IR noise prevent ID."),
        ]
        for tech_status, reason in cases:
            v = generate_label_free_verdict(
                LabelFreeObservationInput(
                    observation_id=f"IMG:cct20:{tech_status}",
                    modality="image",
                    signal_usable=False,
                    technical_status=tech_status,
                    is_non_biological_trigger=False,
                    is_confirmed_artefact=False,
                    non_bio_reason=reason,
                    has_embedding=False,
                ),
                None,
                "nn_sim",
                0.92,
            )
            self.assertEqual(v.primary_verdict, VERDICT_AMBIGUOUS, f"{tech_status} must be ambiguous")
            self.assertEqual(v.technical_status, tech_status)
            self.assertEqual(v.bank_status, "unavailable")

    def test_genuine_artefacts_and_non_wildlife_become_noise_or_artefact(self) -> None:
        cases = [
            ("confirmed_artefact", False, True, "Confirmed rain/microphone clipping artefact."),
            ("corrupt_signal", True, False, "Unreadable corrupted audio file."),
            ("confirmed_non_wildlife_trigger", True, False, "MegaDetector detected vehicle (conf=0.84)."),
        ]
        for tech_status, is_non_bio, is_art, reason in cases:
            v = generate_label_free_verdict(
                LabelFreeObservationInput(
                    observation_id=f"OBS:test:{tech_status}",
                    modality="image" if "non_wildlife" in tech_status else "audio",
                    signal_usable=False,
                    technical_status=tech_status,
                    is_non_biological_trigger=is_non_bio,
                    is_confirmed_artefact=is_art,
                    non_bio_reason=reason,
                    has_embedding=False,
                ),
                None,
                "proto_margin",
                0.0365,
            )
            self.assertEqual(v.primary_verdict, VERDICT_NOISE_OR_ARTEFACT)
            self.assertEqual(v.technical_status, tech_status)

    def test_253_no_animal_detection_mapped_to_ambiguous_not_noise(self) -> None:
        data = json.loads(P3_JSON.read_text(encoding="utf-8"))
        img = data["image"]
        self.assertEqual(img["non_ok_status_counts"], {"no_animal_detection": 253})
        self.assertEqual(img["non_ok_technical_status_counts"], {"detector_no_detection": 253})
        self.assertEqual(img["non_ok_verdict_counts"], {VERDICT_AMBIGUOUS: 253})

    def test_leave_self_out_prevents_exact_self_match(self) -> None:
        aud_bank = ReferenceBankModel.from_npz(REPO / "outputs/v2/banks/audio_species_bank.npz", modality="audio")
        target_id = aud_bank.bank_obs_ids[0]
        target_vec = aud_bank.bank_embeddings[0]
        scored, n_excl = score_single_leave_self_out(target_vec, aud_bank, {target_id})
        self.assertEqual(n_excl, 1)
        # Cannot match itself with cosine similarity 1.0 (unless another distinct recording is identical)
        self.assertLess(scored["nn_sim"], 0.99999)

    def test_baseline_48_integration_status_and_self_match_exclusion(self) -> None:
        st = json.loads(INT_JSON.read_text(encoding="utf-8"))
        df = pd.read_csv(INT_CSV)
        self.assertEqual(len(df), 48)
        self.assertEqual(st["total_observations_scored"], 48)
        self.assertFalse(st["dataset_labels_used_in_verdicts"])
        self.assertEqual(st["cross_modal_links"], 0)
        self.assertEqual(st["audio_bank"]["embedding_dim"], 1024)
        self.assertFalse(st["audio_bank"]["is_perch"])
        self.assertEqual(st["image_bank"]["embedding_dim"], 768)
        self.assertEqual(st["image_bank"]["model_revision"], "2957b322090f9cb17ae72c71981c7218a28d81e0")
        # Confirmed real overlaps are excluded via leave-self-out
        self.assertEqual(st["audio_bank"]["self_match_observations_excluded"], 1)
        self.assertEqual(st["image_bank"]["self_match_observations_excluded"], 7)
        # All 3 detector no_detection rows must be ambiguous (NOT noise_or_artefact)
        no_det = df[df["technical_status"] == "detector_no_detection"]
        self.assertEqual(len(no_det), 3)
        self.assertTrue((no_det["primary_verdict"] == VERDICT_AMBIGUOUS).all())
        # All 5 non-wildlife triggers (3 vehicle + 2 person) must be noise_or_artefact
        nw = df[df["technical_status"] == "confirmed_non_wildlife_trigger"]
        self.assertEqual(len(nw), 5)
        self.assertTrue((nw["primary_verdict"] == VERDICT_NOISE_OR_ARTEFACT).all())

    def test_dashboard_reflects_phase31_open_set_integration(self) -> None:
        app_path = str(REPO / "src/dashboard/app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0)
        sec1_md = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn("Phase 3.1 label-free open-set banks", sec1_md)

        at9 = AppTest.from_file(app_path, default_timeout=30)
        at9.run()
        at9.sidebar.radio[0].set_value("9. Data Quality & System Status").run()
        self.assertEqual(len(at9.exception), 0)
        sec9_md = "\n".join(str(m.value) for m in at9.markdown)
        self.assertIn("Phase 3.1 Label-Free Open-Set Engine", sec9_md)
        self.assertGreaterEqual(len(at9.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
