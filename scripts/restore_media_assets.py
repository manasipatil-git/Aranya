"""Checksum-verified media asset restoration helper for ARANYA.

Uses existing tracked metadata (`data/images/sample_image_metadata.csv`) and the
pinned MegaDetector V6 checkpoint SHA-256 to check or restore gitignored media
files on a fresh clone without silently skipping or overwriting verified files.

Modes:
  --dry-run (default) : Report present/missing/mismatched assets with zero downloads or writes.
  --verify-only       : Same as --dry-run, exits non-zero if any required asset is missing or bad.
  --download-images   : Download missing CCT20 JPEGs and verify SHA-256 before moving into place.
  --download-weights  : Download missing MDV6-yolov9-c.pt and verify pinned SHA-256.
  --force             : Allow replacing an existing file whose SHA-256 does not match.

Note:
  BirdCLEF 2024 audio files (`data/audio/sample_audio/`) require user Kaggle
  authentication (`kaggle auth login`) and competition-rule acceptance, so this
  script never downloads them automatically.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import pandas as pd
import requests

SAMPLE_IMAGE_META = Path("data/images/sample_image_metadata.csv")
MD_WEIGHTS_URL = "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1"
MD_WEIGHTS_PATH = Path("models_cache/megadetector/MDV6-yolov9-c.pt")
MD_WEIGHTS_SHA256 = "daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4"
MD_WEIGHTS_BYTES = 51_572_347


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 64), b""):
            h.update(chunk)
    return h.hexdigest()


def check_asset(path: Path, expected_sha256: str) -> str:
    if not path.is_file():
        return "missing"
    actual = sha256_file(path).lower()
    return "ok" if actual == expected_sha256.lower() else "sha256_mismatch"


def download_and_verify(
    url: str,
    dest: Path,
    expected_sha256: str,
    expected_bytes: int | None = None,
    timeout: int = 60,
    max_attempts: int = 3,
) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}"
                else:
                    h = hashlib.sha256()
                    got = 0
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 128):
                            if chunk:
                                f.write(chunk)
                                h.update(chunk)
                                got += len(chunk)
                    actual_sha = h.hexdigest().lower()
                    if expected_bytes is not None and got != expected_bytes:
                        tmp.unlink(missing_ok=True)
                        last_err = f"size_mismatch:{got}_vs_{expected_bytes}"
                    elif actual_sha != expected_sha256.lower():
                        tmp.unlink(missing_ok=True)
                        last_err = f"sha256_mismatch:{actual_sha[:12]}_vs_{expected_sha256[:12]}"
                    else:
                        tmp.replace(dest)
                        return True, "restored_verified"
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_attempts:
            time.sleep(1.5)
    return False, last_err


def load_image_assets(sample_meta_csv: Path) -> list[dict]:
    if not sample_meta_csv.is_file():
        raise FileNotFoundError(f"Sample image metadata not found: {sample_meta_csv}")
    df = pd.read_csv(sample_meta_csv)
    assets = []
    for row in df.to_dict(orient="records"):
        url = str(row["source_url"]).strip()
        local_path = Path(str(row["local_path"]).strip())
        sha = str(row["original_sha256"]).strip().lower()
        if not url.startswith("https://"):
            raise ValueError(f"Refusing non-HTTPS URL for {local_path}: {url}")
        assets.append({
            "kind": "cct20_image",
            "id": str(row["observation_id"]),
            "path": local_path,
            "url": url,
            "expected_sha256": sha,
            "expected_bytes": None,
        })
    return assets


def main() -> int:
    parser = argparse.ArgumentParser(description="Check or restore ARANYA media assets with SHA-256 verification.")
    parser.add_argument("--sample-meta", type=Path, default=SAMPLE_IMAGE_META, help="Path to sample_image_metadata.csv")
    parser.add_argument("--verify-only", action="store_true", help="Verify only; exit 1 if any asset is missing/bad.")
    parser.add_argument("--download-images", action="store_true", help="Download missing CCT20 images with SHA-256 check.")
    parser.add_argument("--download-weights", action="store_true", help="Download missing MegaDetector V6 weights.")
    parser.add_argument("--include-weights", action="store_true", help="Include MegaDetector V6 weights in check/verify.")
    parser.add_argument("--force", action="store_true", help="Allow overwriting an existing file with a SHA-256 mismatch.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root directory.")
    args = parser.parse_args()

    root = args.root
    assets = load_image_assets(root / args.sample_meta)
    check_weights = args.download_weights or args.include_weights
    if check_weights:
        assets.append({
            "kind": "megadetector_weights",
            "id": "MDV6-yolov9-c",
            "path": MD_WEIGHTS_PATH,
            "url": MD_WEIGHTS_URL,
            "expected_sha256": MD_WEIGHTS_SHA256,
            "expected_bytes": MD_WEIGHTS_BYTES,
        })

    ok_count = 0
    missing_count = 0
    mismatch_count = 0
    restored_count = 0
    failed_count = 0

    for item in assets:
        full_path = root / item["path"]
        status = check_asset(full_path, item["expected_sha256"])

        if status == "ok":
            ok_count += 1
            continue

        should_download = (
            (item["kind"] == "cct20_image" and args.download_images)
            or (item["kind"] == "megadetector_weights" and args.download_weights)
        )
        if status == "sha256_mismatch" and should_download and not args.force:
            print(f"[REFUSED] {item['path'].as_posix()} sha256 mismatch (pass --force to replace)")
            mismatch_count += 1
            continue

        if should_download:
            ok, msg = download_and_verify(
                item["url"],
                full_path,
                item["expected_sha256"],
                expected_bytes=item["expected_bytes"],
            )
            if ok:
                restored_count += 1
                print(f"[RESTORED] {item['path'].as_posix()} (SHA-256 verified)")
            else:
                failed_count += 1
                print(f"[FAILED]   {item['path'].as_posix()} -> {msg}")
        else:
            if status == "missing":
                missing_count += 1
                print(f"[MISSING]  {item['path'].as_posix()}")
            else:
                mismatch_count += 1
                print(f"[MISMATCH] {item['path'].as_posix()}")

    print(
        f"\nSummary: ok={ok_count}, restored={restored_count}, "
        f"missing={missing_count}, sha256_mismatch={mismatch_count}, failed={failed_count}"
    )
    print(
        "Reminder: BirdCLEF 2024 audio requires Kaggle authentication; "
        "BioCLIP 2 crops are regenerated with scripts/run_megadetector.py after restoring raw images and weights."
    )

    if (args.verify_only or args.download_images or args.download_weights) and (
        missing_count > 0 or mismatch_count > 0 or failed_count > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
