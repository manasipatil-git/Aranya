"""Automated tests for ARANYA Evidence Collector."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.falsification_engine.evidence_collector import EvidenceCollector, collect_project_evidence
from src.falsification_engine.models import is_valid_observation_id


class TestEvidenceCollector(unittest.TestCase):
    def test_real_project_collection_and_separation(self) -> None:
        records, status = collect_project_evidence(".")
        self.assertEqual(status["audio_observations"], 20)
        self.assertEqual(status["image_observations"], 28)
        self.assertEqual(status["total_observations"], 48)
        self.assertEqual(status["cross_modal_links"], 0)
        self.assertFalse(status["audio_embedding_is_perch"])
        self.assertTrue(status["audio_embedding_status"]["available"])
        self.assertEqual(status["audio_embedding_status"]["shape"], [20, 1024])
        self.assertTrue(status["bioclip_status"]["available"])
        self.assertEqual(status["bioclip_status"]["shape"], [20, 768])
        self.assertEqual(status["bioclip_status"]["model_name"], "imageomics/bioclip-2")
        self.assertEqual(status["validation_issue_count"], 0)
        for r in records:
            self.assertTrue(is_valid_observation_id(r.observation_id))
            self.assertEqual(r.linked_observation_ids, [])
            self.assertEqual(r.link_status, "unlinked_independent_dataset")

    def test_invalid_observation_ids_rejected(self) -> None:
        self.assertFalse(is_valid_observation_id(""))
        self.assertFalse(is_valid_observation_id(None))
        self.assertFalse(is_valid_observation_id("BAD:birdclef:xc123"))
        self.assertFalse(is_valid_observation_id("AUD:onlytwo"))
        self.assertFalse(is_valid_observation_id("CROP:cct20: "))
        self.assertTrue(is_valid_observation_id("AUD:birdclef2024:bkskit1:XC762276"))
        self.assertTrue(is_valid_observation_id("CROP:cct20:abc123:det0"))

    def test_invalid_embedding_dimensions_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "outputs" / "images"
            img_dir.mkdir(parents=True)
            idx_df = pd.DataFrame(
                [
                    {
                        "embedding_row": 0,
                        "observation_id": "CROP:cct20:img1:det0",
                        "crop_filename": "data/images/crops/img1_det0.jpg",
                        "image_filename": "img1.jpg",
                        "embedding_dim": 1,
                        "model_name": "test-model",
                        "model_version": "0.1",
                        "is_l2_normalized": True,
                        "processing_status": "ok",
                    }
                ]
            )
            idx_path = img_dir / "image_embedding_index.csv"
            idx_df.to_csv(idx_path, index=False)

            collector = EvidenceCollector(root)
            # Case A: 1D array
            npy_1d = img_dir / "bad_1d.npy"
            np.save(npy_1d, np.ones(10, dtype=np.float32))
            arr, st = collector._validate_embeddings(npy_1d, idx_df, "crop_filename", "bioclip")
            self.assertIsNone(arr)
            self.assertFalse(st["available"])
            self.assertIn("invalid_embedding_ndim:1", st["issues"])

            # Case B: (N, 1) collapsed dimension
            npy_col = img_dir / "bad_col.npy"
            np.save(npy_col, np.ones((1, 1), dtype=np.float32))
            arr, st = collector._validate_embeddings(npy_col, idx_df, "crop_filename", "bioclip")
            self.assertIsNone(arr)
            self.assertIn("invalid_embedding_dim:1", st["issues"])

            # Case C: Non-finite values
            npy_nan = img_dir / "bad_nan.npy"
            np.save(npy_nan, np.array([[np.nan, 1.0, 2.0]], dtype=np.float32))
            arr, st = collector._validate_embeddings(npy_nan, idx_df, "crop_filename", "bioclip")
            self.assertIsNone(arr)
            self.assertIn("non_finite_values_in_embeddings", st["issues"])

            # Case D: Row count mismatch
            npy_mm = img_dir / "bad_mm.npy"
            np.save(npy_mm, np.ones((2, 4), dtype=np.float32))
            arr, st = collector._validate_embeddings(npy_mm, idx_df, "crop_filename", "bioclip")
            self.assertIsNone(arr)
            self.assertTrue(any("row_mismatch" in i for i in st["issues"]))

    def test_missing_bioclip_and_optional_integration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "outputs" / "images"
            img_dir.mkdir(parents=True)
            shutil.copy2("outputs/images/megadetector_detections.csv", img_dir / "megadetector_detections.csv")
            shutil.copy2("outputs/images/image_metadata.csv", img_dir / "image_metadata.csv")

            # Without BioCLIP
            c1 = EvidenceCollector(root)
            recs1 = c1.collect_image_records()
            self.assertFalse(c1.bioclip_status["available"])
            self.assertEqual(len(recs1), 28)
            animal_rec = next(r for r in recs1 if r.quality_evidence["image_detection_category"] == "animal")
            self.assertIn("bioclip_embeddings_not_available", animal_rec.missing_or_insufficient_evidence)

            # With valid BioCLIP index & embeddings (synthetic unit vectors for test only)
            det = pd.read_csv(img_dir / "megadetector_detections.csv")
            crops = det.dropna(subset=["crop_filename"]).reset_index(drop=True)
            idx_rows = [
                {
                    "embedding_row": i,
                    "observation_id": row["observation_id"],
                    "crop_filename": row["crop_filename"],
                    "image_filename": row["image_filename"],
                    "embedding_dim": 8,
                    "model_name": "synthetic-test-bioclip",
                    "model_version": "test",
                    "is_l2_normalized": True,
                    "processing_status": "ok",
                }
                for i, row in crops.iterrows()
            ]
            pd.DataFrame(idx_rows).to_csv(img_dir / "image_embedding_index.csv", index=False)
            rng = np.random.default_rng(0)
            vecs = rng.normal(size=(len(crops), 8)).astype(np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            np.save(img_dir / "bioclip_embeddings.npy", vecs)

            c2 = EvidenceCollector(root)
            recs2 = c2.collect_image_records()
            self.assertTrue(c2.bioclip_status["available"])
            animal_rec2 = next(r for r in recs2 if r.quality_evidence["image_detection_category"] == "animal")
            self.assertEqual(animal_rec2.embedding_evidence["embedding_dim"], 8)
            self.assertIsNotNone(animal_rec2.embedding_evidence["nearest_neighbor_similarity"])

    def test_missing_metadata_recorded_not_invented(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "outputs" / "images"
            img_dir.mkdir(parents=True)
            det = pd.DataFrame(
                [
                    {
                        "observation_id": "IMG:cct20:nometa",
                        "parent_image_observation_id": "IMG:cct20:nometa",
                        "image_filename": "nometa.jpg",
                        "source_dataset": "cct20",
                        "detection_index": 0,
                        "detection_category": "empty",
                        "detection_confidence": 0.0,
                        "bbox_x": None,
                        "bbox_y": None,
                        "bbox_w": None,
                        "bbox_h": None,
                        "crop_filename": None,
                        "image_width": 640,
                        "image_height": 480,
                        "capture_timestamp": None,
                        "location_id": None,
                        "latitude": None,
                        "longitude": None,
                        "dataset_species_label": "empty",
                        "detector_model": "MegaDetector-V6-MDV6-yolov9-c",
                        "processing_status": "no_detection",
                        "error": None,
                    }
                ]
            )
            det.to_csv(img_dir / "megadetector_detections.csv", index=False)
            c = EvidenceCollector(root)
            recs = c.collect_image_records()
            self.assertEqual(len(recs), 1)
            self.assertIsNone(recs[0].dataset_context["location"]["latitude"])
            self.assertIsNone(recs[0].dataset_context["capture_timestamp"])
            self.assertIn("missing_geolocation", recs[0].missing_or_insufficient_evidence)
            self.assertIn("missing_capture_timestamp", recs[0].missing_or_insufficient_evidence)
            self.assertIn("image_metadata_row_missing", recs[0].missing_or_insufficient_evidence)


if __name__ == "__main__":
    unittest.main()
