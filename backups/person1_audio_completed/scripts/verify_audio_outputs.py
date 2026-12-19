"""Verify all Person 1 audio pipeline outputs and print exact versions & summary."""

import importlib.metadata as im
import sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("outputs/audio")


def main() -> None:
    print("=== Software Versions ===")
    print(f"Python: {sys.version.split()[0]}")
    for pkg in [
        "birdnet",
        "ai-edge-litert",
        "onnxruntime",
        "kaggle",
        "pandas",
        "numpy",
        "scipy",
        "scikit-learn",
        "soundfile",
    ]:
        try:
            print(f"{pkg}: {im.version(pkg)}")
        except im.PackageNotFoundError:
            print(f"{pkg}: NOT INSTALLED")

    emb_path = OUT_DIR / "birdnet_embeddings.npy"
    emb = np.load(emb_path)
    idx = pd.read_csv(OUT_DIR / "audio_embedding_index.csv")
    meta = pd.read_csv(OUT_DIR / "audio_metadata.csv")
    qual = pd.read_csv(OUT_DIR / "audio_quality_report.csv")
    bnet = pd.read_csv(OUT_DIR / "birdnet_results.csv")
    queue = pd.read_csv(OUT_DIR / "audio_investigation_queue.csv")
    sens = pd.read_csv(OUT_DIR / "audio_hdbscan_sensitivity.csv")

    norms = np.linalg.norm(emb, axis=1)
    idx_sorted = idx.sort_values("embedding_row").reset_index(drop=True)
    expected_rows = list(range(len(idx_sorted)))
    fn_sets = {
        "audio_metadata.csv": set(meta["filename"]),
        "audio_quality_report.csv": set(qual["filename"]),
        "birdnet_results.csv": set(bnet["filename"]),
        "audio_embedding_index.csv": set(idx_sorted["filename"]),
        "audio_investigation_queue.csv": set(queue["filename"]),
    }
    first_set = next(iter(fn_sets.values()))
    all_fn_match = all(s == first_set for s in fn_sets.values())

    assert emb.ndim == 2 and emb.shape == (len(idx_sorted), 1024), f"Bad emb shape: {emb.shape}"
    assert np.all(np.isfinite(emb)), "Non-finite values found in embeddings"
    assert list(idx_sorted["embedding_row"]) == expected_rows, "Non-contiguous embedding_row"
    assert all_fn_match, "Filename mismatch across output CSVs"
    assert np.allclose(norms, 1.0, atol=1e-4), f"Embeddings not unit-normalized: {norms}"

    print("\n=== Integrity Checks: ALL PASSED ===")
    print(f"Embedding file: {emb_path.as_posix()} (is_perch={bool(idx_sorted['is_perch'].iloc[0])})")
    print(f"Shape: {emb.shape}, dtype: {emb.dtype}")
    print(f"All finite: True")
    print(f"L2 norm range: [{norms.min():.6f}, {norms.max():.6f}]")
    print(f"Exact filename alignment across all 5 CSVs: {all_fn_match} ({len(first_set)} files)")
    print(f"Contiguous embedding_row 0..{len(idx_sorted) - 1}: True")

    print("\n=== HDBSCAN Cluster Composition (min_cluster_size=2, min_samples=1) ===")
    for cid, grp in queue.groupby("ev5_hdbscan_cluster_id"):
        label = f"Cluster {cid}" if cid != -1 else "Outliers (-1)"
        items = [f"{r.primary_label} ({r.dataset_common_name})" for r in grp.itertuples()]
        print(f"{label} [n={len(grp)}]: " + ", ".join(items))

    print("\n=== Output Files Present ===")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  {p.as_posix()}  ({p.stat().st_size:,} bytes)")

    print("\n=== HDBSCAN Sensitivity ===")
    print(sens.to_string(index=False))

    print("\n=== Disagreements / No-Detection Cases ===")
    flagged = queue[queue["preliminary_verdict"] != "known_species"]
    for r in flagged.itertuples():
        print(
            f"  - {r.filename} | label={r.dataset_common_name} | "
            f"birdnet={r.birdnet_prediction or 'NONE'} ({r.ev3_birdnet_confidence:.4f}) | "
            f"cluster={r.ev5_hdbscan_cluster_id} | nn_sim={r.ev4_nearest_neighbor_similarity:.4f} | "
            f"dur={r.duration_sec:.2f}s | flags={r.ev8_artefact_notes}"
        )


if __name__ == "__main__":
    main()
