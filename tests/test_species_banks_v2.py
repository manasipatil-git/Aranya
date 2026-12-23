"""Automated tests for ARANYA Phase 2 species-reference banks & leak-proof datasets."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_audio_species_bank_v2 import (
    l2_norm_rows,
    predict_queries,
    recompute_audio_metrics,
)

REPO = Path(__file__).resolve().parent.parent
AUD_MANIFEST = REPO / "data/v2/audio_manifest.csv"
IMG_MANIFEST = REPO / "data/v2/image_manifest.csv"
AUD_BANK_NPZ = REPO / "outputs/v2/banks/audio_species_bank.npz"
AUD_VAL_PREDS = REPO / "outputs/v2/eval/audio_val_predictions.csv"
AUD_TEST_PREDS = REPO / "outputs/v2/eval/audio_test_predictions.csv"
RECOG_JSON = REPO / "outputs/v2/eval/recognition.json"
SPLIT_AUDIT_JSON = REPO / "outputs/v2/eval/split_leakage_audit.json"


class TestPhase2SpeciesBanks(unittest.TestCase):
    def test_audio_manifest_no_duplicates_no_leakage_no_synthetic(self) -> None:
        df = pd.read_csv(AUD_MANIFEST)
        self.assertEqual(len(df), 300)
        self.assertEqual(df["primary_label"].nunique(), 30)
        self.assertEqual(df["filename"].duplicated().sum(), 0)
        self.assertEqual(df["observation_id"].duplicated().sum(), 0)
        self.assertFalse(df["is_synthetic"].any())

        held = set(df.loc[df["is_held_out_species"], "primary_label"])
        self.assertEqual(len(held), 5)
        bank = df[df["split"] == "bank"]
        val = df[df["split"] == "val"]
        test = df[df["split"] == "test"]
        self.assertEqual(len(set(bank["primary_label"]) & held), 0)
        self.assertEqual(len(set(val["primary_label"]) & held), 0)

        # Within-species author & location leakage must be strictly zero
        for a, b in [(bank, val), (bank, test), (val, test)]:
            for sp in set(a["primary_label"]) & set(b["primary_label"]):
                auth_a = set(a.loc[a["primary_label"] == sp, "author"].astype(str).str.strip().str.lower())
                auth_b = set(b.loc[b["primary_label"] == sp, "author"].astype(str).str.strip().str.lower())
                self.assertEqual(len(auth_a & auth_b), 0, f"Author leakage for {sp}")
                loc_a = set(a.loc[a["primary_label"] == sp, "loc_key"].astype(str))
                loc_b = set(b.loc[b["primary_label"] == sp, "loc_key"].astype(str))
                self.assertEqual(len(loc_a & loc_b), 0, f"Location leakage for {sp}")

    def test_image_manifest_no_duplicates_no_leakage_no_synthetic(self) -> None:
        df = pd.read_csv(IMG_MANIFEST)
        self.assertEqual(len(df), 1440)
        self.assertEqual(df["dataset_species_label"].nunique(), 12)
        self.assertEqual(df["image_filename"].duplicated().sum(), 0)
        self.assertEqual(df["observation_id"].duplicated().sum(), 0)
        self.assertEqual(df["seq_id"].duplicated().sum(), 0)
        self.assertFalse(df["is_synthetic"].any())
        self.assertEqual(df["latitude"].notna().sum(), 0)
        self.assertEqual(df["longitude"].notna().sum(), 0)

        held = set(df.loc[df["is_held_out_class"], "dataset_species_label"])
        self.assertEqual(len(held), 2)
        bank = df[df["split"] == "bank"]
        val = df[df["split"] == "val"]
        test = df[df["split"] == "test"]
        self.assertEqual(len(set(bank["dataset_species_label"]) & held), 0)
        self.assertEqual(len(set(val["dataset_species_label"]) & held), 0)

        for a, b in [(bank, val), (bank, test), (val, test)]:
            for cls in set(a["dataset_species_label"]) & set(b["dataset_species_label"]):
                la = set(a.loc[a["dataset_species_label"] == cls, "location_id"].astype(str)) - {""}
                lb = set(b.loc[b["dataset_species_label"] == cls, "location_id"].astype(str)) - {""}
                self.assertEqual(len(la & lb), 0, f"Camera location leakage for {cls}")
                sa = set(a.loc[a["dataset_species_label"] == cls, "seq_id"].astype(str)) - {""}
                sb = set(b.loc[b["dataset_species_label"] == cls, "seq_id"].astype(str)) - {""}
                self.assertEqual(len(sa & sb), 0, f"Camera sequence leakage for {cls}")

    def test_audio_bank_integrity_and_no_held_out(self) -> None:
        self.assertTrue(AUD_BANK_NPZ.is_file(), "audio_species_bank.npz missing")
        bank = np.load(AUD_BANK_NPZ, allow_pickle=False)
        protos = bank["prototypes"]
        emb = bank["bank_embeddings"]
        species = set(bank["species_codes"].tolist())
        support = bank["support_counts"]

        self.assertFalse(bool(bank["is_perch"]))
        self.assertEqual(protos.dtype, np.float32)
        self.assertEqual(emb.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(protos)))
        self.assertTrue(np.all(np.isfinite(emb)))
        self.assertTrue(np.allclose(np.linalg.norm(protos, axis=1), 1.0, atol=1e-4))
        self.assertTrue(np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4))
        self.assertTrue(np.all(support >= int(bank["min_support"])))

        df = pd.read_csv(AUD_MANIFEST)
        held = set(df.loc[df["is_held_out_species"], "primary_label"])
        self.assertEqual(len(species & held), 0)
        self.assertEqual(len(set(bank["bank_labels"].tolist()) & held), 0)
        # Ensure only bank split IDs entered the bank
        bank_allowed_ids = set(df.loc[df["split"] == "bank", "observation_id"])
        self.assertTrue(set(bank["bank_obs_ids"].tolist()).issubset(bank_allowed_ids))

    def test_prototype_reproducibility_similarity_determinism_and_abstention(self) -> None:
        bank_npz = np.load(AUD_BANK_NPZ, allow_pickle=False)
        bank = {k: bank_npz[k] for k in bank_npz.files}
        # Recompute prototypes directly from stored bank_embeddings and verify exact match
        recomputed = []
        for sp in bank["species_codes"]:
            mask = bank["bank_labels"] == sp
            mean_v = np.mean(bank["bank_embeddings"][mask], axis=0, keepdims=True)
            recomputed.append(l2_norm_rows(mean_v)[0])
        recomputed_mat = np.vstack(recomputed).astype(np.float32)
        self.assertTrue(np.allclose(recomputed_mat, bank["prototypes"], atol=1e-5))

        # Similarity ranking determinism & safe abstention on orthogonal/synthetic query vector
        q_df = pd.DataFrame([
            {
                "observation_id": "AUD:birdclef2024:test:q0",
                "filename": "test/q0.ogg",
                "split": "held_out_test",
                "primary_label": "synthetic_unknown",
                "is_held_out_species": True,
            }
        ])
        q_vec = bank["prototypes"][:1].copy()
        p1 = predict_queries(q_df, q_vec, bank, abstention_threshold=0.99)
        p2 = predict_queries(q_df, q_vec, bank, abstention_threshold=0.99)
        pd.testing.assert_frame_equal(p1, p2)
        # With threshold above similarity, query must abstain safely as unknown_to_bank
        p_abs = predict_queries(q_df, -q_vec, bank, abstention_threshold=0.10)
        self.assertTrue(bool(p_abs["abstained_unknown_to_bank"].iloc[0]))
        self.assertEqual(str(p_abs["final_prediction"].iloc[0]), "unknown_to_bank")

    def test_audio_metrics_recompute_from_saved_predictions(self) -> None:
        recog = json.loads(RECOG_JSON.read_text(encoding="utf-8"))
        aud = recog["audio"]
        bank = np.load(AUD_BANK_NPZ, allow_pickle=False)
        preds = pd.read_csv(AUD_TEST_PREDS)
        thr = float(aud["val_calibration"]["threshold_top1_proto_sim"])

        recomp, _ = recompute_audio_metrics(preds, bank["species_codes"].tolist(), thr)
        saved = aud["test_metrics"]
        self.assertEqual(recomp["n_known_test"], saved["n_known_test"])
        self.assertEqual(recomp["n_held_out_test"], saved["n_held_out_test"])
        self.assertEqual(recomp["known_closed_set_top1_accuracy"], saved["known_closed_set_top1_accuracy"])
        self.assertEqual(recomp["known_closed_set_top5_accuracy"], saved["known_closed_set_top5_accuracy"])
        self.assertEqual(recomp["known_closed_set_macro_f1"], saved["known_closed_set_macro_f1"])
        self.assertEqual(
            recomp["unknown_to_bank_detection"]["auroc"],
            saved["unknown_to_bank_detection"]["auroc"],
        )

        # Ensure audit report exists and matches zero leakage
        audit = json.loads(SPLIT_AUDIT_JSON.read_text(encoding="utf-8"))
        self.assertEqual(audit["audio_audit"]["held_out_in_bank"], 0)
        self.assertEqual(audit["image_audit"]["held_out_in_bank"], 0)


if __name__ == "__main__":
    unittest.main()
