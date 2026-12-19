"""Generate official BioCLIP 2 (imageomics/bioclip-2) image embeddings for Person 2 crops.

Usage:
  # Stage 8/9: 2-crop CPU smoke test (does not write output files)
  python scripts/run_bioclip2.py --smoke-test

  # Stage 10: Process all 20 verified animal crops from megadetector_detections.csv
  python scripts/run_bioclip2.py
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata as im
import json
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

DETECTIONS_CSV = Path("outputs/images/megadetector_detections.csv")
EMB_OUT = Path("outputs/images/bioclip_embeddings.npy")
INDEX_OUT = Path("outputs/images/image_embedding_index.csv")
METRICS_OUT = Path("models_cache/bioclip2_run_metrics.json")

MODEL_REPO = "imageomics/bioclip-2"
PINNED_REVISION = "2957b322090f9cb17ae72c71981c7218a28d81e0"
LOCAL_MODEL_DIR = Path("models_cache/bioclip-2")
EXPECTED_SAFETENSORS_BYTES = 1_710_517_724


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_memory_snapshot() -> dict[str, float]:
    """Return current/peak process RSS and system available RAM in MB."""
    snap: dict[str, float] = {}
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        proc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            snap["rss_mb"] = round(pmc.WorkingSetSize / (1024**2), 2)
            snap["peak_rss_mb"] = round(pmc.PeakWorkingSetSize / (1024**2), 2)
            snap["peak_pagefile_mb"] = round(pmc.PeakPagefileUsage / (1024**2), 2)
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            snap["sys_avail_ram_mb"] = round(ms.ullAvailPhys / (1024**2), 2)
            snap["sys_total_ram_mb"] = round(ms.ullTotalPhys / (1024**2), 2)
    return snap


def verify_local_bioclip2_dir(model_dir: Path) -> Path:
    cfg = model_dir / "open_clip_config.json"
    weights = model_dir / "open_clip_model.safetensors"
    if not cfg.is_file():
        raise FileNotFoundError(f"Missing BioCLIP 2 config: {cfg}")
    if not weights.is_file():
        raise FileNotFoundError(f"Missing BioCLIP 2 safetensors weights: {weights}")
    actual_bytes = weights.stat().st_size
    if actual_bytes != EXPECTED_SAFETENSORS_BYTES:
        raise ValueError(
            f"Weight file size mismatch for {weights}: got {actual_bytes:,} bytes, "
            f"expected {EXPECTED_SAFETENSORS_BYTES:,} bytes (refusing to load unverified checkpoint)."
        )
    return weights


def load_verified_crops(csv_path: Path) -> pd.DataFrame:
    det = pd.read_csv(csv_path)
    crops = det[det["crop_filename"].notna()].copy().reset_index(drop=True)
    if crops.empty:
        raise ValueError(f"No non-null crop_filename rows found in {csv_path}")
    if not crops["crop_filename"].is_unique:
        raise ValueError("Duplicate crop_filename detected in megadetector_detections.csv")
    if not crops["observation_id"].is_unique:
        raise ValueError("Duplicate observation_id detected among crop rows")
    return crops


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BioCLIP 2 image embedding inference on CPU.")
    parser.add_argument("--smoke-test", action="store_true", help="Run only 2 crops without saving outputs.")
    parser.add_argument("--model-dir", type=Path, default=LOCAL_MODEL_DIR)
    parser.add_argument("--device", default="cpu", choices=["cpu"])
    args = parser.parse_args()

    torch.set_num_threads(min(4, max(1, (torch.get_num_threads() or 4))))
    open_clip_ver = im.version("open_clip_torch")
    timm_ver = im.version("timm")
    safetensors_ver = im.version("safetensors")
    model_version = f"{MODEL_REPO}@{PINNED_REVISION} (open_clip_torch {open_clip_ver}, safetensors)"

    print("=== Environment ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"torch: {torch.__version__} | torchvision: {im.version('torchvision')}")
    print(f"open_clip_torch: {open_clip_ver} | timm: {timm_ver} | safetensors: {safetensors_ver}")
    print(f"device: {args.device} | precision: fp32 | batch_size: 1 | threads: {torch.get_num_threads()}")
    mem_start = get_memory_snapshot()
    print(f"Memory before load: {mem_start}")

    weights_path = verify_local_bioclip2_dir(args.model_dir)
    print(f"Verified local BioCLIP 2 weights: {weights_path} ({weights_path.stat().st_size:,} bytes)")

    crops = load_verified_crops(DETECTIONS_CSV)
    if args.smoke_test:
        crops = crops.head(2).copy().reset_index(drop=True)
        print(f"\n=== SMOKE TEST MODE: {len(crops)} crops ===")
    else:
        print(f"\n=== FULL RUN: {len(crops)} crops ===")

    t_load0 = time.perf_counter()
    model, _, preprocess = open_clip.create_model_and_transforms(
        f"local-dir:{args.model_dir.as_posix()}",
        precision="fp32",
        device=args.device,
    )
    model.eval()
    load_sec = time.perf_counter() - t_load0
    mem_after_load = get_memory_snapshot()
    print(f"Model loaded in {load_sec:.2f}s | Memory after load: {mem_after_load}")

    embeddings: list[np.ndarray] = []
    index_rows: list[dict] = []
    per_crop_ms: list[float] = []

    t_inf0 = time.perf_counter()
    with torch.inference_mode():
        for row_idx, r in crops.iterrows():
            crop_path = Path(str(r["crop_filename"]))
            if not crop_path.is_file():
                raise FileNotFoundError(
                    f"Missing crop file required for row {row_idx} ({r['observation_id']}): {crop_path}"
                )
            tc0 = time.perf_counter()
            with Image.open(crop_path) as im_obj:
                rgb = im_obj.convert("RGB")
                tensor = preprocess(rgb).unsqueeze(0).to(device=args.device, dtype=torch.float32)
            feat = model.encode_image(tensor)
            vec = feat.squeeze(0).detach().cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(vec)):
                raise ValueError(f"Non-finite embedding generated for {crop_path}")
            raw_norm = float(np.linalg.norm(vec))
            if raw_norm <= 0.0:
                raise ValueError(f"Zero-norm embedding generated for {crop_path}")
            unit_vec = (vec / raw_norm).astype(np.float32)
            dt_ms = (time.perf_counter() - tc0) * 1000.0
            per_crop_ms.append(dt_ms)

            embeddings.append(unit_vec)
            index_rows.append(
                {
                    "embedding_row": int(row_idx),
                    "observation_id": str(r["observation_id"]),
                    "crop_filename": str(r["crop_filename"]),
                    "image_filename": str(r["image_filename"]),
                    "embedding_dim": int(unit_vec.shape[0]),
                    "model_name": MODEL_REPO,
                    "model_version": model_version,
                    "is_l2_normalized": True,
                    "raw_l2_norm": round(raw_norm, 6),
                    "processing_status": "ok",
                    "error": "",
                }
            )
            print(
                f"  [{row_idx+1:2d}/{len(crops)}] {r['observation_id']} | "
                f"dim={unit_vec.shape[0]} | raw_norm={raw_norm:.4f} | "
                f"unit_norm={float(np.linalg.norm(unit_vec)):.6f} | {dt_ms:.1f} ms"
            )

    total_inf_sec = time.perf_counter() - t_inf0
    mem_after_inf = get_memory_snapshot()

    emb_mat = np.stack(embeddings, axis=0).astype(np.float32)
    norms = np.linalg.norm(emb_mat, axis=1)
    assert emb_mat.ndim == 2 and emb_mat.shape[0] == len(index_rows)
    assert np.all(np.isfinite(emb_mat))
    assert np.allclose(norms, 1.0, atol=1e-5)

    sim = emb_mat @ emb_mat.T
    print("\n=== Embedding Summary ===")
    print(f"Shape: {emb_mat.shape}, dtype: {emb_mat.dtype}")
    print(f"All finite: {bool(np.all(np.isfinite(emb_mat)))}")
    print(f"L2 norm range: [{norms.min():.6f}, {norms.max():.6f}]")
    print(f"Value range:   [{emb_mat.min():.6f}, {emb_mat.max():.6f}]")
    print(f"Inference total: {total_inf_sec:.2f}s (mean {np.mean(per_crop_ms):.1f} ms/crop, median {np.median(per_crop_ms):.1f} ms/crop)")
    print(f"Memory after inference: {mem_after_inf}")

    if args.smoke_test:
        print(f"Pairwise cosine sim (crop0 vs crop1): {float(sim[0, 1]):.4f}")
        print("\nSMOKE TEST PASSED (no output files written).")
        return

    # Save full outputs
    EMB_OUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMB_OUT, emb_mat)
    idx_df = pd.DataFrame(index_rows)
    idx_df.to_csv(INDEX_OUT, index=False)

    # Off-diagonal similarity summary
    off_diag = sim[~np.eye(len(sim), dtype=bool)]
    bobcat_idx = [i for i, r in enumerate(index_rows) if "593735c1-23d2-11e8-a6a3-ec086b02610b" in r["image_filename"]]
    bobcat_sims = {}
    for i_pos in range(len(bobcat_idx)):
        for j_pos in range(i_pos + 1, len(bobcat_idx)):
            i, j = bobcat_idx[i_pos], bobcat_idx[j_pos]
            bobcat_sims[f"{index_rows[i]['observation_id']} vs {index_rows[j]['observation_id']}"] = round(float(sim[i, j]), 4)

    # Print nearest neighbor sanity check (with dataset labels strictly for qualitative inspection)
    label_map = dict(zip(crops["observation_id"], crops["dataset_species_label"]))
    nn_matches = 0
    print("\n=== Nearest-Neighbor Cosine Similarity Sanity Check ===")
    for i, r in enumerate(index_rows):
        row_sim = sim[i].copy()
        row_sim[i] = -2.0
        j = int(np.argmax(row_sim))
        li = label_map.get(r["observation_id"], "?")
        lj = label_map.get(index_rows[j]["observation_id"], "?")
        same = li == lj
        if same:
            nn_matches += 1
        print(f"  {i:2d} {li:9s} ({r['observation_id'].split(':')[-1]}) -> nn={lj:9s} ({index_rows[j]['observation_id'].split(':')[-1]}) sim={row_sim[j]:.4f} {'[same]' if same else ''}")

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": im.version("torchvision"),
        "open_clip_torch": open_clip_ver,
        "timm": timm_ver,
        "safetensors": safetensors_ver,
        "model_repo": MODEL_REPO,
        "revision_sha": PINNED_REVISION,
        "weights_bytes": int(weights_path.stat().st_size),
        "n_crops": int(emb_mat.shape[0]),
        "embedding_dim": int(emb_mat.shape[1]),
        "dtype": str(emb_mat.dtype),
        "emb_file_bytes": int(EMB_OUT.stat().st_size),
        "l2_norm_min": float(norms.min()),
        "l2_norm_max": float(norms.max()),
        "val_min": float(emb_mat.min()),
        "val_max": float(emb_mat.max()),
        "off_diag_sim_min": float(off_diag.min()),
        "off_diag_sim_median": float(np.median(off_diag)),
        "off_diag_sim_max": float(off_diag.max()),
        "bobcat_multi_crop_sims": bobcat_sims,
        "nn_same_label_count": nn_matches,
        "load_sec": round(load_sec, 2),
        "inference_total_sec": round(total_inf_sec, 2),
        "per_crop_ms_mean": round(float(np.mean(per_crop_ms)), 1),
        "per_crop_ms_median": round(float(np.median(per_crop_ms)), 1),
        "threads": int(torch.get_num_threads()),
        "mem_before_load": mem_start,
        "mem_after_load": mem_after_load,
        "mem_after_inference": mem_after_inf,
    }
    METRICS_OUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSaved: {EMB_OUT} ({EMB_OUT.stat().st_size:,} bytes)")
    print(f"Saved: {INDEX_OUT} ({INDEX_OUT.stat().st_size:,} bytes)")
    print(f"Saved: {METRICS_OUT}")


if __name__ == "__main__":
    main()

