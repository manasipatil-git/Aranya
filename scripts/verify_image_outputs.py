"""Verify all Person 2 (MegaDetector + CCT20) image pipeline outputs.

Modes:
  --require-media (default) : Full-media check (raw JPEGs, SHA-256, crop files & dims).
  --metadata-only           : Fresh-clone check validating CSVs, IDs, bboxes, no invented
                              lat/lon, and Person 1 backup manifest without requiring
                              gitignored media binaries on disk.
"""

import argparse
import hashlib
import importlib.metadata as im
import sys
from pathlib import Path
import pandas as pd
from PIL import Image

OUT_DIR = Path("outputs/images")
DET_CSV = OUT_DIR / "megadetector_detections.csv"
IMG_CSV = OUT_DIR / "image_metadata.csv"
DL_CSV = OUT_DIR / "image_download_log.csv"
SAMPLE_CSV = Path("data/images/sample_image_metadata.csv")
RAW_DIR = Path("data/images/raw")
CROPS_DIR = Path("data/images/crops")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 64), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Person 2 MegaDetector image pipeline outputs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--metadata-only",
        action="store_true",
        help="Verify tracked CSV metadata, IDs, bboxes, and manifests without requiring raw/crop media binaries.",
    )
    mode.add_argument(
        "--require-media",
        action="store_true",
        help="Require all raw images and animal crops to exist on disk and match hashes/dimensions (default).",
    )
    args = parser.parse_args()
    require_media = not args.metadata_only

    print("=== Software Versions ===")
    print(f"Python: {sys.version.split()[0]}")
    for pkg in ["torch", "torchvision", "ultralytics", "PytorchWildlife", "pillow", "opencv-python", "pandas", "numpy", "requests"]:
        try:
            print(f"{pkg}: {im.version(pkg)}")
        except im.PackageNotFoundError:
            print(f"{pkg}: NOT INSTALLED")
    print(f"Verification mode: {'metadata-only' if not require_media else 'full-media (--require-media)'}")

    det = pd.read_csv(DET_CSV)
    img = pd.read_csv(IMG_CSV)
    sample = pd.read_csv(SAMPLE_CSV)
    dl = pd.read_csv(DL_CSV)

    # 1. Source image metadata uniqueness & optional full-media SHA-256 verification
    assert len(img) == len(sample), f"image_metadata rows {len(img)} != sample rows {len(sample)}"
    assert img["image_filename"].is_unique, "Duplicate image_filename in image_metadata.csv"
    assert img["observation_id"].is_unique, "Duplicate observation_id in image_metadata.csv"

    expected_sha = dict(zip(sample["image_filename"], sample["original_sha256"]))
    missing_raw: list[str] = []
    bad_raw_sha: list[str] = []
    for r in img.itertuples():
        assert bool(r.sha256_unchanged) is True, f"sha256_unchanged not True for {r.image_filename}"
        p = RAW_DIR / str(r.image_filename)
        if not require_media:
            continue
        if not p.exists():
            missing_raw.append(p.as_posix())
            continue
        with Image.open(p) as im_obj:
            w, h = im_obj.size
            assert w > 0 and h > 0, f"Invalid raw image size: {p}"
        actual_sha = sha256_file(p)
        if actual_sha != expected_sha[r.image_filename]:
            bad_raw_sha.append(p.as_posix())

    # 2. Check no invented latitude/longitude
    assert img["latitude"].isna().all(), "Unexpected non-null latitude in CCT20 image_metadata"
    assert img["longitude"].isna().all(), "Unexpected non-null longitude in CCT20 image_metadata"
    assert det["latitude"].isna().all(), "Unexpected non-null latitude in CCT20 detections"
    assert det["longitude"].isna().all(), "Unexpected non-null longitude in CCT20 detections"

    # 3. Validate detection IDs, numeric confidences, bounding boxes, and crops
    assert det["observation_id"].is_unique, "Duplicate observation_id in megadetector_detections.csv"
    assert pd.api.types.is_numeric_dtype(det["detection_confidence"]), "detection_confidence not numeric"
    valid_conf = det["detection_confidence"].dropna()
    assert ((valid_conf >= 0.0) & (valid_conf <= 1.0)).all(), "Confidence out of [0, 1]"

    non_null_bboxes = det.dropna(subset=["bbox_x", "bbox_y", "bbox_w", "bbox_h"])
    for r in non_null_bboxes.itertuples():
        bx, by, bw, bh = float(r.bbox_x), float(r.bbox_y), float(r.bbox_w), float(r.bbox_h)
        assert 0.0 <= bx <= 1.0 and 0.0 <= by <= 1.0, f"bbox origin out of range: {r.observation_id}"
        assert 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0, f"bbox size out of range: {r.observation_id}"
        assert bx + bw <= 1.0 + 1e-5 and by + bh <= 1.0 + 1e-5, f"bbox exceeds image bounds: {r.observation_id}"

    non_null_crops = det.dropna(subset=["crop_filename"])
    assert non_null_crops["crop_filename"].is_unique, "Duplicate crop_filename"
    crop_dims = []
    missing_crops: list[str] = []
    for r in non_null_crops.itertuples():
        cp = Path(str(r.crop_filename))
        if not require_media:
            continue
        if not cp.exists():
            missing_crops.append(cp.as_posix())
            continue
        with Image.open(cp) as cim:
            cw, ch = cim.size
        assert cw >= 8 and ch >= 8, f"Crop too small: {cp} ({cw}x{ch})"
        exp_w = float(r.bbox_w) * float(r.image_width)
        exp_h = float(r.bbox_h) * float(r.image_height)
        assert abs(cw - exp_w) <= 2.0 and abs(ch - exp_h) <= 2.0, (
            f"Crop dim mismatch for {cp}: actual=({cw},{ch}) vs bbox=({exp_w:.1f},{exp_h:.1f})"
        )
        crop_dims.append((cw, ch))

    if require_media and (missing_raw or bad_raw_sha or missing_crops):
        print("\n=== PERSON 2 FULL-MEDIA VERIFICATION FAILED ===")
        if missing_raw:
            print(f"Missing raw images ({len(missing_raw)}):")
            for mp in missing_raw:
                print(f"  - {mp}")
        if bad_raw_sha:
            print(f"SHA-256 mismatched raw images ({len(bad_raw_sha)}):")
            for bp in bad_raw_sha:
                print(f"  - {bp}")
        if missing_crops:
            print(f"Missing animal crops ({len(missing_crops)}):")
            for mc in missing_crops:
                print(f"  - {mc}")
        print(
            "Hint: Run `python scripts/restore_media_assets.py --verify-only` to inspect assets, "
            "or use `--metadata-only` on a fresh clone without media binaries."
        )
        return 1

    # 4. Ensure crop count in image_metadata matches non-null crops in detections
    assert int(img["crop_count"].sum()) == len(non_null_crops), "crop_count sum mismatch"

    # 5. Check all errors explicitly recorded if any
    n_err_img = int((img["processing_status"] == "error").sum())
    n_err_det = int((det["processing_status"] == "error").sum())
    if n_err_img > 0:
        assert img.loc[img["processing_status"] == "error", "error"].notna().all()
    if n_err_det > 0:
        assert det.loc[det["processing_status"] == "error", "error"].notna().all()

    # 6. Verify Person 1 backup manifest untouched
    p1_manifest = Path("backups/person1_audio_completed/MANIFEST_SHA256.txt")
    p1_lines = [l for l in p1_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    p1_bad = 0
    for line in p1_lines:
        exp_h, _, rel = line.split(None, 2)
        if sha256_file(p1_manifest.parent / rel) != exp_h:
            p1_bad += 1
    assert p1_bad == 0, f"Person 1 backup modified ({p1_bad} mismatches)!"

    label_mode = "METADATA-ONLY" if not require_media else "FULL-MEDIA"
    print(f"\n=== ALL PERSON 2 VERIFICATION CHECKS PASSED ({label_mode}) ===")
    if require_media:
        print(f"Source images downloaded/verified: {len(dl)} logged, {len(img)} verified & SHA-256 unchanged")
    else:
        print(f"Source images metadata verified:   {len(dl)} logged, {len(img)} records (media binaries skipped)")
    print(f"Image processing statuses:         {img['processing_status'].value_counts().to_dict()}")
    print(f"Detection rows:                    {len(det)}")
    print(f"Detection category counts:         {det['detection_category'].value_counts(dropna=False).to_dict()}")
    print(f"Detection status counts:           {det['processing_status'].value_counts(dropna=False).to_dict()}")
    if require_media:
        print(f"Animal crops verified:             {len(non_null_crops)}")
    else:
        print(f"Animal crop metadata records:      {len(non_null_crops)} (files not checked in metadata-only mode)")
    if crop_dims:
        ws = [d[0] for d in crop_dims]
        hs = [d[1] for d in crop_dims]
        print(f"Crop width range (px):             min={min(ws)}, median={sorted(ws)[len(ws)//2]}, max={max(ws)}")
        print(f"Crop height range (px):            min={min(hs)}, median={sorted(hs)[len(hs)//2]}, max={max(hs)}")
    print(f"Zero invented lat/lon:             True")
    print(f"Person 1 backup untouched:         True ({len(p1_lines)} files, 0 mismatches)")

    print("\n=== Exact Per-Image Summary ===")
    cols = ["dataset_species_label", "location_id", "n_detections", "n_animal_detections", "crop_count", "processing_status", "image_filename"]
    print(img[cols].to_string(index=False))

    print("\n=== Interesting / Disagreement Cases ===")
    print("Dataset 'empty' images vs MegaDetector:")
    print(img[img["dataset_species_label"] == "empty"][["image_filename", "n_detections", "n_animal_detections", "processing_status"]].to_string(index=False))
    print("\nDataset 'car' images vs MegaDetector:")
    print(det[det["dataset_species_label"] == "car"][["image_filename", "detection_category", "detection_confidence", "crop_filename", "processing_status"]].to_string(index=False))
    print("\nAnimal-labeled images with 0 detections:")
    miss = img[(~img["dataset_species_label"].isin(["empty", "car"])) & (img["n_animal_detections"] == 0)]
    print(miss[["image_filename", "dataset_species_label", "n_detections", "processing_status"]].to_string(index=False) if len(miss) else "  (none)")


    return 0


if __name__ == "__main__":
    raise SystemExit(main())
