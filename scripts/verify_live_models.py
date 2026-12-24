"""Check the live models against the team's saved evaluation on real held-out data.

    python scripts/verify_live_models.py audio     # needs data/v2/audio_files + BirdNET
    python scripts/verify_live_models.py image     # needs data/v2/image_raw + both image models
    python scripts/verify_live_models.py audio --stored-only   # decisions from saved fingerprints, no models

For each held-out file: run the live model, compare its fingerprint with the saved
one, and compare the known/unknown decision. Results go to outputs/live/ (not Git).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.live import engine  # noqa: E402  (sets model paths before anything imports birdnet)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.falsification_engine.open_set_v2 import score_queries_label_free  # noqa: E402

SPLITS = ("test", "held_out_test")  # never used to build or calibrate the bank
SAME_MODEL_COSINE = 0.99


def saved(modality: str) -> dict[str, np.ndarray]:
    data = np.load(REPO / f"outputs/v2/banks/{modality}_embeddings_v2.npz", allow_pickle=False)
    good = data["embeddings"]
    norms = np.linalg.norm(good, axis=1, keepdims=True)
    return {str(i): v for i, v, n in zip(data["observation_ids"], good / np.where(norms > 0, norms, 1), norms[:, 0]) if n > 0}


def live_vector(modality: str, path: Path) -> np.ndarray | None:
    if modality == "audio":
        _, vector, segments = engine.run_audio_model(path)
        return vector if segments else None
    from PIL import Image, ImageOps

    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    best = engine.best_animal(engine.run_detector(image), *image.size)
    if best is None:
        return None
    vector = engine.run_image_encoder(image.crop(best["pixels"]))
    return vector / np.linalg.norm(vector)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("modality", choices=["audio", "image"])
    parser.add_argument("--stored-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="files per split (0 = all)")
    args = parser.parse_args()
    m = args.modality
    folder = REPO / ("data/v2/audio_files" if m == "audio" else "data/v2/image_raw")
    column = "filename" if m == "audio" else "image_filename"
    manifest = pd.read_csv(REPO / f"data/v2/{m}_manifest.csv")
    bank, (score_name, threshold), stored = engine._bank(m), engine._threshold(m), saved(m)
    rows, missing = [], 0
    for split in SPLITS:
        part = manifest[manifest["split"] == split]
        for _, row in (part.head(args.limit) if args.limit else part).iterrows():
            old = stored.get(row["observation_id"])
            if old is None:
                continue
            old_score = score_queries_label_free(old[None, :], bank)[0]
            record = {"split": split, "file": row[column], "saved_accepts": bool(old_score[score_name] >= threshold)}
            if not args.stored_only:
                path = folder / row[column]
                if not path.is_file():
                    missing += 1
                    continue
                try:
                    vector = live_vector(m, path)
                except engine.ModelUnavailable as exc:
                    print(f"STOPPED: {exc}")
                    return 2
                if vector is None:
                    record.update(cosine=None, live_accepts=None)
                else:
                    new_score = score_queries_label_free(vector[None, :], bank)[0]
                    record.update(cosine=round(float(np.dot(vector, old)), 4),
                                  live_accepts=bool(new_score[score_name] >= threshold))
            rows.append(record)
    if not rows:
        print(f"STOPPED: none of the held-out files were found in {folder} ({missing} missing).")
        return 2

    key = "saved_accepts" if args.stored_only else "live_accepts"
    summary = {"modality": m, "mode": "saved fingerprints (no model run)" if args.stored_only else "LIVE model run",
               "files_checked": len(rows), "files_missing": missing}
    for split, meaning in (("test", "known species accepted (higher is better)"),
                           ("held_out_test", "unseen species wrongly accepted (lower is better)")):
        part = [r for r in rows if r["split"] == split and r.get(key) is not None]
        summary[meaning] = f"{sum(r[key] for r in part)} of {len(part)}"
    if not args.stored_only:
        cosines = [r["cosine"] for r in rows if r["cosine"] is not None]
        agree = [r["live_accepts"] == r["saved_accepts"] for r in rows if r["live_accepts"] is not None]
        summary.update(lowest_fingerprint_similarity=min(cosines, default=None),
                       no_animal_detected=sum(r["cosine"] is None for r in rows),
                       decisions_matching_saved=f"{sum(agree)} of {len(agree)}",
                       reproduces_saved_model=bool(cosines) and min(cosines) >= SAME_MODEL_COSINE)
    out = REPO / "outputs/live"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"verification_{m}{'_stored' if args.stored_only else ''}.json").write_text(
        json.dumps({"summary": summary, "files": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
