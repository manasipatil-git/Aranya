"""Unified ARANYA model setup, checksum verification, and optional live smoke test.

    python scripts/setup_models.py                 # check & download BirdNET + MegaDetector
    python scripts/setup_models.py --check-only    # verify cached files & SHA-256 only
    python scripts/setup_models.py --smoke-test    # also run real CPU inference on 1 audio + 1 image

BioCLIP 2 is strictly optional (>= 4 GB free RAM + 1.71 GB weights, or Colab T4 GPU).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BIRDNET_DIR = REPO / "models_cache" / "birdnet"
BIRDNET_FILE = BIRDNET_DIR / "acoustic-models" / "v2.4" / "tf" / "model-fp16.tflite"
BIRDNET_SHA256 = "5C64BA3FFAB264CCBFAFE784896392051A86BE63B0CC507E7683DB7DF114546B"

MD_FILE = REPO / "models_cache" / "megadetector" / "MDV6-yolov9-c.pt"
MD_SHA256 = "DAA6CD5D2E3FD52754889CD9C702F73C0349A8388318952E6EAF83E0667543E4"

BIOCLIP_FILE = REPO / "models_cache" / "bioclip-2" / "open_clip_model.safetensors"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def is_online(host: str = "zenodo.org", port: int = 443, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def free_ram_gb() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().available / (1024**3)
    except Exception:
        return None


def setup_birdnet(online: bool, check_only: bool) -> dict:
    if importlib.util.find_spec("birdnet") is None:
        return {"status": "missing_package", "detail": "Install requirements.txt inside .venv"}
    if BIRDNET_FILE.is_file():
        digest = sha256_file(BIRDNET_FILE)
        ok = digest == BIRDNET_SHA256
        return {
            "status": "ready" if ok else "checksum_warning",
            "size_mb": round(BIRDNET_FILE.stat().st_size / 1e6, 2),
            "sha256": digest,
            "checksum_match": ok,
        }
    if check_only or not online:
        return {"status": "offline_or_missing", "detail": "Run online to auto-download 24.7 MB FP16 weights"}
    os.environ["BIRDNET_APP_DATA"] = str(BIRDNET_DIR)
    BIRDNET_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("[setup_models] Downloading & initialising BirdNET v2.4 FP16 (~25 MB)...", flush=True)
    try:
        import birdnet

        birdnet.load("acoustic", "2.4", "tf", precision="fp16", library="litert")
        dt = time.perf_counter() - t0
        digest = sha256_file(BIRDNET_FILE) if BIRDNET_FILE.is_file() else None
        return {
            "status": "ready" if digest == BIRDNET_SHA256 else "downloaded",
            "init_sec": round(dt, 2),
            "sha256": digest,
            "checksum_match": digest == BIRDNET_SHA256,
        }
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


def setup_megadetector(online: bool, check_only: bool) -> dict:
    if importlib.util.find_spec("ultralytics") is None:
        return {"status": "missing_package", "detail": "Install requirements.txt inside .venv"}
    if MD_FILE.is_file():
        digest = sha256_file(MD_FILE)
        ok = digest == MD_SHA256
        return {
            "status": "ready" if ok else "checksum_mismatch",
            "size_mb": round(MD_FILE.stat().st_size / 1e6, 2),
            "sha256": digest,
            "checksum_match": ok,
        }
    if check_only or not online:
        return {"status": "offline_or_missing", "detail": "Run online to auto-download 49.2 MB MDV6 weights"}
    t0 = time.perf_counter()
    print("[setup_models] Downloading MegaDetector V6 (~49 MB) from Zenodo...", flush=True)
    rc = subprocess.call([sys.executable, str(REPO / "scripts" / "download_megadetector_weights.py")], cwd=str(REPO))
    if rc != 0 or not MD_FILE.is_file():
        return {"status": "error", "detail": "Download failed; check internet access to zenodo.org"}
    digest = sha256_file(MD_FILE)
    return {
        "status": "ready" if digest == MD_SHA256 else "checksum_mismatch",
        "init_sec": round(time.perf_counter() - t0, 2),
        "sha256": digest,
        "checksum_match": digest == MD_SHA256,
    }


def check_bioclip2() -> dict:
    avail = free_ram_gb()
    has_pkgs = importlib.util.find_spec("open_clip") is not None and importlib.util.find_spec("torch") is not None
    has_weights = BIOCLIP_FILE.is_file()
    return {
        "status": "ready" if (has_pkgs and has_weights) else "optional_deferred",
        "packages_installed": has_pkgs,
        "weights_present": has_weights,
        "free_ram_gb": round(avail, 2) if avail is not None else None,
        "required_free_ram_gb": 4.0,
        "weights_size_gb": 1.71,
        "install_hint": "See docs/phase2_1_image_bank_setup.md (pip install open_clip_torch timm ftfy)",
    }


def run_smoke_tests() -> dict:
    from src.live import engine

    out: dict = {}
    audio_candidates = list((REPO / "data/audio/sample_audio").rglob("*.ogg")) + list((REPO / "data/v2/audio_files").rglob("*.ogg"))
    if audio_candidates:
        ap = audio_candidates[0]
        t0 = time.perf_counter()
        res = engine.analyse(ap, ap.read_bytes(), ap.name)
        out["audio"] = {
            "sample": ap.name,
            "verdict": res["verdict"],
            "detections": len(res.get("detections", [])),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    else:
        out["audio"] = {"status": "skipped_no_sample_audio"}

    img_candidates = list((REPO / "data/images/raw").glob("*.jpg")) + list((REPO / "data/images/crops").glob("*.jpg"))
    if img_candidates:
        ip = img_candidates[0]
        t0 = time.perf_counter()
        res = engine.analyse(ip, ip.read_bytes(), ip.name)
        out["image"] = {
            "sample": ip.name,
            "verdict": res["verdict"],
            "detections": len(res.get("detections", [])),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "notes": res.get("notes", []),
        }
    else:
        out["image"] = {"status": "skipped_no_sample_image"}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Do not download anything")
    parser.add_argument("--smoke-test", action="store_true", help="Run real BirdNET & MegaDetector inference check")
    args = parser.parse_args()

    online = is_online()
    print(f"Internet connectivity: {'ONLINE' if online else 'OFFLINE'}")
    b = setup_birdnet(online, args.check_only)
    m = setup_megadetector(online, args.check_only)
    c = check_bioclip2()
    print(f"BirdNET v2.4 FP16:     {b}")
    print(f"MegaDetector V6:       {m}")
    print(f"BioCLIP 2 (optional):  {c}")

    if args.smoke_test:
        print("\nRunning real CPU smoke inference...")
        sm = run_smoke_tests()
        print(f"Smoke test results:    {sm}")

    bad = m.get("status") == "checksum_mismatch"
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
