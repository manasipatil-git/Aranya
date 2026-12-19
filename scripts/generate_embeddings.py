"""Generate L2-normalized pretrained bioacoustic embeddings for ARANYA sample audio.

Supports two modes:
- --model birdnet (default, works offline now via cached BirdNET v2.4 fp16 LiteRT)
  Generates 1024-dim segment embeddings via `model.encode(...)`, mean-pools per
  recording, and L2-normalizes each recording vector.
  Clearly tagged as a documented fallback (`is_perch=False`) until Perch v2 is run.
- --model perch_v2 (requires TensorFlow >= 2.20 and internet for first model download)
  Uses `birdnet.load_perch_v2(device="CPU")`, mean-pools per recording, and
  L2-normalizes each vector. Saves `outputs/audio/perch_embeddings.npy`.

Outputs:
- birdnet mode:
  - outputs/audio/birdnet_embeddings.npy
  - outputs/audio/audio_embedding_index.csv
- perch_v2 mode:
  - outputs/audio/perch_embeddings.npy
  - outputs/audio/audio_embedding_index.csv
"""

import argparse
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "models_cache" / "birdnet"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("BIRDNET_APP_DATA", str(CACHE_DIR))

import birdnet  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METADATA_CSV = Path("outputs/audio/audio_metadata.csv")
OUT_DIR = Path("outputs/audio")
INDEX_CSV = OUT_DIR / "audio_embedding_index.csv"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0 or not np.isfinite(norm):
        return vec
    return vec / norm


def pool_embeddings_for_file(enc_result, file_idx: int) -> tuple[np.ndarray, int, float]:
    """Mean-pool valid (non-masked) segment embeddings for one input file."""
    emb = enc_result.embeddings  # expected shape: (n_inputs, max_n_segments, emb_dim)
    masked = getattr(enc_result, "embeddings_masked", None)

    file_emb = np.asarray(emb[file_idx], dtype=np.float32)
    if file_emb.ndim == 1:
        return l2_normalize(file_emb), 1, float(np.linalg.norm(file_emb))

    if masked is not None:
        m = np.asarray(masked[file_idx], dtype=bool)
        if m.ndim == 2:
            # Collapse feature dimension: segment is valid if not all dims are masked
            seg_valid = ~np.all(m, axis=1)
        else:
            seg_valid = ~m
        valid_segs = file_emb[seg_valid] if seg_valid.any() else file_emb[:0]
    else:
        norms = np.linalg.norm(file_emb, axis=1)
        valid_segs = file_emb[norms > 0]

    n_valid = int(len(valid_segs))
    if n_valid == 0:
        return np.zeros(file_emb.shape[-1], dtype=np.float32), 0, 0.0

    # Also zero out any masked individual entries before averaging
    pooled = np.mean(valid_segs, axis=0).astype(np.float32)
    assert pooled.shape == (file_emb.shape[-1],), f"Unexpected pooled shape: {pooled.shape}"
    raw_norm = float(np.linalg.norm(pooled))
    return l2_normalize(pooled), n_valid, raw_norm


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ARANYA audio embeddings.")
    parser.add_argument(
        "--model",
        choices=["birdnet", "perch_v2"],
        default="birdnet",
        help="Embedding model backend (default: birdnet fallback).",
    )
    args = parser.parse_args()

    if not METADATA_CSV.exists():
        raise FileNotFoundError(f"Audio metadata not found: {METADATA_CSV}")

    meta = pd.read_csv(METADATA_CSV)
    file_paths = [Path(str(p)) for p in meta["local_path"]]

    t0 = time.perf_counter()
    if args.model == "perch_v2":
        model_label = "Perch-v2-CPU"
        is_perch = True
        npy_path = OUT_DIR / "perch_embeddings.npy"
        print("Loading Google Perch v2 (CPU) via birdnet.load_perch_v2()...", flush=True)
        model = birdnet.load_perch_v2(device="CPU")
    else:
        model_label = "BirdNET-v2.4-fp16-litert-fallback"
        is_perch = False
        npy_path = OUT_DIR / "birdnet_embeddings.npy"
        print("Loading BirdNET v2.4 (tf, fp16, litert) embedding fallback...", flush=True)
        model = birdnet.load("acoustic", "2.4", "tf", precision="fp16", library="litert")

    load_s = time.perf_counter() - t0
    print(f"Model ready in {load_s:.1f}s (embedding_dim={model.get_embeddings_dim()}).", flush=True)

    t1 = time.perf_counter()
    enc = model.encode(
        file_paths,
        n_producers=1,
        n_workers=1,
        batch_size=1,
        device="CPU",
    )
    enc_s = time.perf_counter() - t1
    print(
        f"Encoding finished in {enc_s:.1f}s; raw embeddings shape={enc.embeddings.shape}.",
        flush=True,
    )

    unproc_raw = getattr(enc, "unprocessable_inputs", None)
    if callable(unproc_raw):
        unproc_raw = unproc_raw()
    unproc_list = list(unproc_raw) if unproc_raw is not None and len(unproc_raw) > 0 else []
    unproc_set = {str(Path(str(p)).resolve()).lower() for p in unproc_list}

    # Map enc.inputs order back to our metadata order strictly by resolved path
    input_idx_map = {
        str(Path(str(p)).resolve()).lower(): i
        for i, p in enumerate(enc.inputs)
    }

    vectors = []
    index_rows = []
    emb_dim = int(enc.emb_dim)

    for _, row in meta.iterrows():
        filename = str(row["filename"])
        local_path = Path(str(row["local_path"]))
        abs_key = str(local_path.resolve()).lower()

        if abs_key in unproc_set or abs_key not in input_idx_map:
            status = "unprocessable" if abs_key in unproc_set else "missing_from_output"
            vec = np.zeros(emb_dim, dtype=np.float32)
            n_segs = 0
            raw_norm = 0.0
        else:
            fi = input_idx_map[abs_key]
            vec, n_segs, raw_norm = pool_embeddings_for_file(enc, fi)
            status = "ok" if n_segs > 0 else "empty_embedding"

        emb_row = len(vectors)
        vectors.append(vec)
        index_rows.append(
            {
                "embedding_row": emb_row,
                "filename": filename,
                "local_path": local_path.as_posix(),
                "primary_label": row["primary_label"],
                "common_name": row["common_name"],
                "scientific_name": row["scientific_name"],
                "embedding_file": npy_path.as_posix(),
                "embedding_model": model_label,
                "is_perch": is_perch,
                "embedding_dim": emb_dim,
                "n_segments_pooled": n_segs,
                "raw_l2_norm": round(raw_norm, 5),
                "is_l2_normalized": True,
                "status": status,
            }
        )

    mat = np.vstack(vectors).astype(np.float32)
    assert mat.shape == (len(meta), emb_dim), f"Expected {(len(meta), emb_dim)}, got {mat.shape}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, mat)

    idx_df = pd.DataFrame(index_rows)
    idx_df.to_csv(INDEX_CSV, index=False)

    n_ok = int((idx_df["status"] == "ok").sum())
    print(f"\nSaved embeddings: {npy_path} shape={mat.shape}, dtype={mat.dtype}")
    print(f"Saved index:      {INDEX_CSV} ({len(idx_df)} rows, {n_ok} ok)")
    print(f"Model used:       {model_label} (is_perch={is_perch})")
    print(f"Runtime:          load={load_s:.1f}s, encode={enc_s:.1f}s")


if __name__ == "__main__":
    main()
