"""Verify all Person 3 BioCLIP 2 image embedding outputs against Person 2 detections.

Modes:
  --require-media (default) : Full-media check (requires all 20 crop JPEGs on disk).
  --metadata-only           : Fresh-clone check validating embedding matrix, index,
                              bobcat IDs, model revision, L2 norms, and Person 1 backup
                              without requiring gitignored crop binaries on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as im
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DET_CSV = Path("outputs/images/megadetector_detections.csv")
EMB_PATH = Path("outputs/images/bioclip_embeddings.npy")
IDX_CSV = Path("outputs/images/image_embedding_index.csv")
SMOKE_MD = Path("outputs/images/image_embedding_smoke_test.md")
P1_MANIFEST = Path("backups/person1_audio_completed/MANIFEST_SHA256.txt")

EXPECTED_MODEL_NAME = "imageomics/bioclip-2"
EXPECTED_REVISION_SHA = "2957b322090f9cb17ae72c71981c7218a28d81e0"
REQUIRED_COLS = [
    "embedding_row",
    "observation_id",
    "crop_filename",
    "image_filename",
    "embedding_dim",
    "model_name",
    "model_version",
    "is_l2_normalized",
    "processing_status",
]
BOBCAT_MULTI_IMG = "593735c1-23d2-11e8-a6a3-ec086b02610b.jpg"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 64), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Person 3 BioCLIP 2 image embedding outputs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--metadata-only",
        action="store_true",
        help="Verify tracked embeddings, index alignment, model metadata, and backup without requiring crop files.",
    )
    mode.add_argument(
        "--require-media",
        action="store_true",
        help="Require all indexed crop JPEGs to exist and be readable on disk (default).",
    )
    args = parser.parse_args()
    require_media = not args.metadata_only

    print("=== Software Versions ===")
    print(f"Python: {sys.version.split()[0]}")
    for pkg in ["torch", "torchvision", "open_clip_torch", "timm", "safetensors", "huggingface_hub", "pandas", "numpy", "pillow"]:
        try:
            print(f"{pkg}: {im.version(pkg)}")
        except im.PackageNotFoundError:
            print(f"{pkg}: NOT INSTALLED")
    print(f"Verification mode: {'metadata-only' if not require_media else 'full-media (--require-media)'}")

    # 1. Required files exist
    for p in [DET_CSV, EMB_PATH, IDX_CSV]:
        assert p.is_file(), f"Missing required file: {p}"

    det = pd.read_csv(DET_CSV)
    det_crops = det[det["crop_filename"].notna()].copy().reset_index(drop=True)
    idx = pd.read_csv(IDX_CSV)
    emb = np.load(EMB_PATH)

    # 2. Required schema columns present
    missing_cols = [c for c in REQUIRED_COLS if c not in idx.columns]
    assert not missing_cols, f"Missing required columns in {IDX_CSV}: {missing_cols}"

    # 3. Exact row count & contiguous embedding_row alignment
    assert len(det_crops) == 20, f"Expected 20 verified crops in {DET_CSV}, found {len(det_crops)}"
    assert len(idx) == len(det_crops), f"Index rows ({len(idx)}) != verified crops ({len(det_crops)})"
    assert emb.ndim == 2, f"Expected 2D embedding array, got shape {emb.shape}"
    assert emb.shape[0] == len(idx), f"Embedding rows ({emb.shape[0]}) != index rows ({len(idx)})"
    assert emb.dtype == np.float32, f"Expected dtype float32, got {emb.dtype}"

    idx_sorted = idx.sort_values("embedding_row").reset_index(drop=True)
    assert list(idx_sorted["embedding_row"]) == list(range(len(idx_sorted))), "Non-contiguous embedding_row"

    # 4. No duplicate crop_filename or observation_id; exact match to Person 2
    assert idx_sorted["crop_filename"].is_unique, "Duplicate crop_filename in embedding index"
    assert idx_sorted["observation_id"].is_unique, "Duplicate observation_id in embedding index"
    assert set(idx_sorted["crop_filename"]) == set(det_crops["crop_filename"]), "crop_filename mismatch vs Person 2"
    assert set(idx_sorted["observation_id"]) == set(det_crops["observation_id"]), "observation_id mismatch vs Person 2"

    det_map = det_crops.set_index("crop_filename")
    missing_crops: list[str] = []
    for r in idx_sorted.itertuples():
        ref = det_map.loc[r.crop_filename]
        assert str(r.observation_id) == str(ref["observation_id"]), f"observation_id mismatch for {r.crop_filename}"
        assert str(r.image_filename) == str(ref["image_filename"]), f"image_filename mismatch for {r.crop_filename}"
        if not require_media:
            continue
        # Crop exists on disk and is readable
        cp = Path(str(r.crop_filename))
        if not cp.is_file():
            missing_crops.append(cp.as_posix())
            continue
        with Image.open(cp) as cim:
            w, h = cim.size
            assert w > 0 and h > 0, f"Invalid crop dimensions: {cp}"

    if require_media and missing_crops:
        print("\n=== PERSON 3 FULL-MEDIA VERIFICATION FAILED ===")
        print(f"Missing crop files ({len(missing_crops)}):")
        for mc in missing_crops:
            print(f"  - {mc}")
        print(
            "Hint: Restore raw CCT20 images with scripts/restore_media_assets.py and regenerate crops "
            "with scripts/run_megadetector.py, or run with --metadata-only on a fresh clone."
        )
        return 1

    # 5. All 3 multi-animal bobcat crops preserved
    bobcat_rows = idx_sorted[idx_sorted["image_filename"] == BOBCAT_MULTI_IMG]
    assert len(bobcat_rows) == 3, f"Expected 3 bobcat crops from {BOBCAT_MULTI_IMG}, got {len(bobcat_rows)}"
    expected_bobcat_ids = {
        "CROP:cct20:593735c1-23d2-11e8-a6a3-ec086b02610b:det0",
        "CROP:cct20:593735c1-23d2-11e8-a6a3-ec086b02610b:det1",
        "CROP:cct20:593735c1-23d2-11e8-a6a3-ec086b02610b:det2",
    }
    assert set(bobcat_rows["observation_id"]) == expected_bobcat_ids, "Missing bobcat multi-animal crop IDs"

    # 6. Numeric sanity, finite values, consistent dims, normalization
    assert np.all(np.isfinite(emb)), "Non-finite values found in bioclip_embeddings.npy"
    assert (idx_sorted["embedding_dim"] == emb.shape[1]).all(), "Inconsistent embedding_dim vs array shape"
    norms = np.linalg.norm(emb, axis=1)
    assert bool(idx_sorted["is_l2_normalized"].all()), "Expected is_l2_normalized=True for all rows"
    assert np.allclose(norms, 1.0, atol=1e-4), f"Embeddings not unit-normalized: [{norms.min()}, {norms.max()}]"

    # Check embeddings are not constant/degenerate/zero
    assert np.std(emb) > 1e-3, "Embedding variance unexpectedly tiny"
    sim = emb @ emb.T
    off_diag = sim[~np.eye(len(sim), dtype=bool)]
    assert float(off_diag.max()) < 0.9999, "Suspicious identical embeddings found across distinct crops"

    # 7. Exact model & revision metadata recorded (must be BioCLIP 2, never v1)
    assert (idx_sorted["model_name"] == EXPECTED_MODEL_NAME).all(), (
        f"Unexpected model_name values: {idx_sorted['model_name'].unique()}"
    )
    assert idx_sorted["model_version"].str.contains(EXPECTED_REVISION_SHA, regex=False).all(), (
        f"Missing pinned BioCLIP 2 revision SHA {EXPECTED_REVISION_SHA} in model_version"
    )

    # 8. Explicit error documentation if any non-ok rows exist
    non_ok = idx_sorted[idx_sorted["processing_status"] != "ok"]
    if len(non_ok) > 0:
        assert "error" in idx_sorted.columns and non_ok["error"].notna().all(), (
            "Non-ok rows must explicitly record an error message"
        )

    # 9. Verify Person 1 backup manifest untouched
    p1_lines = [l for l in P1_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    p1_bad = 0
    for line in p1_lines:
        exp_h, exp_sz, rel = line.split(None, 2)
        fp = P1_MANIFEST.parent / rel
        if not fp.is_file() or sha256_file(fp) != exp_h or fp.stat().st_size != int(exp_sz):
            p1_bad += 1
    assert p1_bad == 0, f"Person 1 backup mismatch count: {p1_bad}"

    label_mode = "METADATA-ONLY" if not require_media else "FULL-MEDIA"
    print(f"\n=== ALL PERSON 3 VERIFICATION CHECKS PASSED ({label_mode}) ===")
    print(f"Embedding file:         {EMB_PATH.as_posix()} ({EMB_PATH.stat().st_size:,} bytes)")
    print(f"Index file:             {IDX_CSV.as_posix()} ({len(idx_sorted)} rows)")
    print(f"Smoke test report:      {'PRESENT' if SMOKE_MD.is_file() else 'MISSING'} ({SMOKE_MD.as_posix()})")
    print(f"Model / revision:       {EXPECTED_MODEL_NAME} @ {EXPECTED_REVISION_SHA}")
    print(f"Shape / dtype:          {emb.shape} / {emb.dtype}")
    print(f"All finite:             True")
    print(f"L2 norm range:          [{norms.min():.6f}, {norms.max():.6f}]")
    print(f"Off-diag cosine sim:    min={off_diag.min():.4f}, median={np.median(off_diag):.4f}, max={off_diag.max():.4f}")
    print(f"Bobcat multi-crop IDs:  3/3 preserved ({', '.join(sorted(bobcat_rows['observation_id']))})")
    print(f"Status counts:          {idx_sorted['processing_status'].value_counts().to_dict()}")
    print(f"Person 1 backup intact: True ({len(p1_lines)} files, 0 mismatches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

