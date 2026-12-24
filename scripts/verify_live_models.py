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
import os
import sys
import time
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


def live_audio_vectors_batched(paths: list[Path], batch_size: int = 4) -> list[np.ndarray | None]:
    """Run batched BirdNET encode() mapped by resolved input path (birdnet may reorder enc.inputs)."""
    model = engine._birdnet()
    encoded = model.encode(paths, n_producers=1, n_workers=1, batch_size=batch_size, device="CPU")
    unproc_raw = getattr(encoded, "unprocessable_inputs", None)
    if callable(unproc_raw):
        unproc_raw = unproc_raw()
    unproc_set = {str(Path(str(p)).resolve()).lower() for p in (unproc_raw if unproc_raw is not None else [])}
    input_idx_map = {str(Path(str(p)).resolve()).lower(): i for i, p in enumerate(encoded.inputs)}
    pool_fn = engine._pool_function()
    out: list[np.ndarray | None] = []
    for p in paths:
        key = str(p.resolve()).lower()
        if key in unproc_set or key not in input_idx_map:
            out.append(None)
            continue
        vector, segments, _ = pool_fn(encoded, input_idx_map[key])
        out.append(vector if segments else None)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("modality", choices=["audio", "image"])
    parser.add_argument("--stored-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="files per split (0 = all)")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default=None, help="override BirdNET precision")
    parser.add_argument("--batch-size", type=int, default=4, help="batched audio encode size")
    parser.add_argument("--no-batch", action="store_true", help="use legacy per-file predict()+encode() loop")
    args = parser.parse_args()
    if args.precision:
        os.environ["ARANYA_BIRDNET_PRECISION"] = args.precision
        engine._birdnet.cache_clear()
        engine._close_audio_sessions()
    started = time.perf_counter()
    m = args.modality
    folder = REPO / ("data/v2/audio_files" if m == "audio" else "data/v2/image_raw")
    column = "filename" if m == "audio" else "image_filename"
    manifest = pd.read_csv(REPO / f"data/v2/{m}_manifest.csv")
    bank, (score_name, threshold), stored = engine._bank(m), engine._threshold(m), saved(m)
    rows, missing = [], 0
    pending: list[tuple[dict, Path, np.ndarray]] = []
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
                if m == "audio" and not args.no_batch:
                    pending.append((record, path, old))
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
    if pending:
        try:
            vectors = live_audio_vectors_batched([p for _, p, _ in pending], batch_size=args.batch_size)
        except engine.ModelUnavailable as exc:
            print(f"STOPPED: {exc}")
            return 2
        for (record, _, old), vector in zip(pending, vectors):
            if vector is None:
                record.update(cosine=None, live_accepts=None)
            else:
                vector = vector / np.linalg.norm(vector)
                new_score = score_queries_label_free(vector[None, :], bank)[0]
                record.update(cosine=round(float(np.dot(vector, old)), 4),
                              live_accepts=bool(new_score[score_name] >= threshold))
            rows.append(record)
    if not rows:
        print(f"STOPPED: none of the held-out files were found in {folder} ({missing} missing).")
        return 2

    key = "saved_accepts" if args.stored_only else "live_accepts"
    summary = {"modality": m, "mode": "saved fingerprints (no model run)" if args.stored_only else "LIVE model run",
               "precision": engine._precision() if m == "audio" else None,
               "batched": bool(m == "audio" and not args.stored_only and not args.no_batch),
               "elapsed_sec": round(time.perf_counter() - started, 2),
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
    suffix = "_stored" if args.stored_only else (f"_{args.precision}" if args.precision else "")
    (out / f"verification_{m}{suffix}.json").write_text(
        json.dumps({"summary": summary, "files": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
