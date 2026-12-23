"""Tests for Phase 1.1 baseline stabilisation fixes."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from scripts import restore_media_assets as rma
from scripts import verify_image_embeddings as vie
from scripts import verify_image_outputs as vio
from src.falsification_engine.evidence_collector import collect_project_evidence

REPO = Path(__file__).resolve().parent.parent


class TestBaselineStabilisation(unittest.TestCase):
    def test_relative_npy_path_normalization(self) -> None:
        _, st_rel = collect_project_evidence(".")
        _, st_abs = collect_project_evidence(REPO.resolve())
        self.assertEqual(
            st_rel["audio_embedding_status"]["npy_path"],
            "outputs/audio/birdnet_embeddings.npy",
        )
        self.assertEqual(
            st_abs["audio_embedding_status"]["npy_path"],
            "outputs/audio/birdnet_embeddings.npy",
        )
        self.assertEqual(
            st_rel["bioclip_status"]["npy_path"],
            "outputs/images/bioclip_embeddings.npy",
        )
        self.assertEqual(
            st_abs["bioclip_status"]["npy_path"],
            "outputs/images/bioclip_embeddings.npy",
        )

    def test_verify_image_outputs_metadata_only_vs_require_media_on_fresh_clone(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty_raw = Path(td) / "missing_raw"
            empty_crops = Path(td) / "missing_crops"
            with mock.patch.object(vio, "RAW_DIR", empty_raw), mock.patch.object(vio, "CROPS_DIR", empty_crops):
                # Metadata-only passes without raw/crop binaries
                with mock.patch.object(sys, "argv", ["verify_image_outputs.py", "--metadata-only"]):
                    self.assertEqual(vio.main(), 0)
                # Full-media fails loudly when raw images are absent (no crops touched because Path is repo-relative)
                with mock.patch.object(sys, "argv", ["verify_image_outputs.py", "--require-media"]):
                    self.assertEqual(vio.main(), 1)

    def test_verify_image_embeddings_metadata_only_vs_require_media_on_missing_crops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            det_csv = tmp / "megadetector_detections.csv"
            idx_csv = tmp / "image_embedding_index.csv"
            import pandas as pd

            det = pd.read_csv(REPO / "outputs/images/megadetector_detections.csv")
            idx = pd.read_csv(REPO / "outputs/images/image_embedding_index.csv")
            det["crop_filename"] = det["crop_filename"].apply(
                lambda c: (tmp / "missing_crops" / Path(str(c)).name).as_posix() if pd.notna(c) else c
            )
            idx["crop_filename"] = idx["crop_filename"].apply(
                lambda c: (tmp / "missing_crops" / Path(str(c)).name).as_posix()
            )
            det.to_csv(det_csv, index=False)
            idx.to_csv(idx_csv, index=False)

            with mock.patch.object(vie, "DET_CSV", det_csv), mock.patch.object(vie, "IDX_CSV", idx_csv):
                with mock.patch.object(sys, "argv", ["verify_image_embeddings.py", "--metadata-only"]):
                    self.assertEqual(vie.main(), 0)
                with mock.patch.object(sys, "argv", ["verify_image_embeddings.py", "--require-media"]):
                    self.assertEqual(vie.main(), 1)

    def test_restore_media_assets_hash_checks_and_refuses_overwrite(self) -> None:
        assets = rma.load_image_assets(REPO / "data/images/sample_image_metadata.csv")
        self.assertEqual(len(assets), 25)
        self.assertTrue(all(a["url"].startswith("https://") for a in assets))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Check missing
            sample_target = tmp / "a.jpg"
            self.assertEqual(rma.check_asset(sample_target, "0" * 64), "missing")

            # Check mismatch
            sample_target.write_bytes(b"corrupted")
            self.assertEqual(rma.check_asset(sample_target, "0" * 64), "sha256_mismatch")

            # Check ok
            expected = rma.sha256_file(sample_target)
            self.assertEqual(rma.check_asset(sample_target, expected), "ok")

            # Verify-only fails on fresh root
            res = subprocess.run(
                [sys.executable, str(REPO / "scripts/restore_media_assets.py"), "--root", str(tmp), "--sample-meta", str(REPO / "data/images/sample_image_metadata.csv"), "--verify-only"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("[MISSING]", res.stdout)

            # Refuse overwriting a mismatched file without --force (never calls network)
            first_rel = assets[0]["path"]
            bad_file = tmp / first_rel
            bad_file.parent.mkdir(parents=True, exist_ok=True)
            bad_file.write_bytes(b"tampered")
            meta_one = tmp / "one.csv"
            import pandas as pd

            df_one = pd.read_csv(REPO / "data/images/sample_image_metadata.csv").head(1)
            df_one.to_csv(meta_one, index=False)
            with mock.patch.object(rma, "download_and_verify") as mock_dl:
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "restore_media_assets.py",
                        "--root",
                        str(tmp),
                        "--sample-meta",
                        str(meta_one),
                        "--download-images",
                    ],
                ):
                    rc = rma.main()
            self.assertEqual(rc, 1)
            mock_dl.assert_not_called()

    def test_dashboard_all_9_sections_and_no_stale_bioclip_card(self) -> None:
        app_path = str(REPO / "src/dashboard/app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0)
        sections = list(at.sidebar.radio[0].options)
        self.assertEqual(len(sections), 9)

        # Section 1 must NOT contain stale BioCLIP pending error card
        self.assertEqual(len(at.error), 0)
        combined = "\n".join(
            [str(m.value) for m in at.markdown]
            + [str(i.value) for i in at.info]
            + [str(w.value) for w in at.warning]
        )
        self.assertNotIn("await Person 3", combined)
        self.assertNotIn("Needs review or BioCLIP 2", combined)
        self.assertIn("imageomics/bioclip-2", combined)

        # Every remaining section renders without exception
        for sec in sections[1:]:
            at_s = AppTest.from_file(app_path, default_timeout=30)
            at_s.run()
            at_s.sidebar.radio[0].set_value(sec).run()
            self.assertEqual(len(at_s.exception), 0, f"Exception in section {sec}: {at_s.exception}")


if __name__ == "__main__":
    unittest.main()
