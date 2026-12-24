"""Flexible dataset validator for ARANYA audio, image, and Mission 12 input folders.

    python scripts/validate_dataset.py --modality audio --dir data/audio/sample_audio
    python scripts/validate_dataset.py --modality image --dir data/images/raw
    python scripts/validate_dataset.py --modality mission12 --dir data/ghost/raw

Never prints or exposes hidden BLIND occupancy ground-truth values.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MISSION12_REQUIRED = {
    "sites.csv": {"site_id", "region", "audit_cost"},
    "species.csv": {"species_id"},
    "habitat_by_wave.csv": {"site_id", "wave"},
    "surveys.csv": {"site_id", "wave"},
    "detector_outputs.csv": {"survey_id", "species_id"},
    "reference_occupancy.csv": {"site_id", "species_id", "wave"},
}


def validate_audio(directory: Path) -> dict:
    import soundfile as sf

    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    valid, bad, total_sec = 0, [], 0.0
    for f in files:
        try:
            info = sf.info(str(f))
            valid += 1
            total_sec += float(info.duration)
        except Exception as exc:
            bad.append({"file": str(f.relative_to(directory)), "error": str(exc)})
    return {
        "modality": "audio",
        "directory": str(directory),
        "discovered_files": len(files),
        "readable_files": valid,
        "unreadable_files": bad,
        "total_duration_sec": round(total_sec, 2),
        "ok": len(files) > 0 and len(bad) == 0,
    }


def validate_image(directory: Path) -> dict:
    from PIL import Image

    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    valid, bad = 0, []
    for f in files:
        try:
            with Image.open(f) as im:
                im.verify()
            valid += 1
        except Exception as exc:
            bad.append({"file": str(f.relative_to(directory)), "error": str(exc)})
    return {
        "modality": "image",
        "directory": str(directory),
        "discovered_files": len(files),
        "readable_files": valid,
        "unreadable_files": bad,
        "ok": len(files) > 0 and len(bad) == 0,
    }


def validate_mission12(directory: Path) -> dict:
    import pandas as pd

    missing_files = []
    schema_issues = []
    counts = {}
    for fname, req_cols in MISSION12_REQUIRED.items():
        fp = directory / fname
        if not fp.is_file():
            missing_files.append(fname)
            continue
        # Read ONLY headers (+ site_id for reference_occupancy.csv so `occupied` labels are never read!)
        if fname == "reference_occupancy.csv":
            hdr = list(pd.read_csv(fp, nrows=0).columns)
            lower_map = {c.strip().lower(): c for c in hdr}
            missing = sorted(req_cols - set(lower_map))
            if missing:
                schema_issues.append({"file": fname, "missing_columns": missing})
                continue
            df = pd.read_csv(fp, usecols=[lower_map["site_id"]])
            df.columns = ["site_id"]
            counts["reference_unique_sites"] = int(df["site_id"].astype(str).str.strip().str.upper().nunique())
        else:
            df = pd.read_csv(fp, low_memory=False)
            cols = {c.strip().lower() for c in df.columns}
            missing = sorted(req_cols - cols)
            if missing:
                schema_issues.append({"file": fname, "missing_columns": missing})
            counts[fname] = int(len(df))
    ok = not missing_files and not schema_issues
    return {
        "modality": "mission12",
        "directory": str(directory),
        "missing_files": missing_files,
        "schema_issues": schema_issues,
        "counts": counts,
        "blind_labels_accessed": False,
        "ok": ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=["audio", "image", "mission12"], required=True)
    parser.add_argument("--dir", type=Path, required=True, help="Input directory to validate")
    args = parser.parse_args()

    if not args.dir.is_dir():
        print(json.dumps({"ok": False, "error": f"Directory not found: {args.dir}"}, indent=2))
        return 1

    fn = {"audio": validate_audio, "image": validate_image, "mission12": validate_mission12}[args.modality]
    report = fn(args.dir)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
