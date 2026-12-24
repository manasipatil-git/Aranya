"""Evaluator bootstrap: check connectivity and auto-download BirdNET & MegaDetector weights.

Run automatically by start_aranya.bat (fast no-op when weights are already cached):
    .venv\\Scripts\\python.exe scripts\\bootstrap_evaluator.py

Never crashes offline startup and never downloads restricted datasets or BioCLIP 2 (1.71 GB).
"""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BIRDNET_DIR = REPO / "models_cache" / "birdnet"
BIRDNET_FILE = BIRDNET_DIR / "acoustic-models" / "v2.4" / "tf" / "model-fp16.tflite"
MD_FILE = REPO / "models_cache" / "megadetector" / "MDV6-yolov9-c.pt"
BIOCLIP_FILE = REPO / "models_cache" / "bioclip-2" / "open_clip_model.safetensors"


def check_internet(host: str = "zenodo.org", port: int = 443, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_birdnet(online: bool) -> str:
    if importlib.util.find_spec("birdnet") is None:
        return "MISSING PACKAGE (install requirements.txt inside .venv)"
    if BIRDNET_FILE.is_file() and BIRDNET_FILE.stat().st_size > 1_000_000:
        return f"READY ({BIRDNET_FILE.stat().st_size / 1e6:.1f} MB cached)"
    if not online:
        return "OFFLINE (cannot download 24.7 MB BirdNET v2.4 FP16 weights)"
    print("[ARANYA] Downloading & initialising BirdNET v2.4 FP16 weights (~25 MB)...", flush=True)
    os.environ["BIRDNET_APP_DATA"] = str(BIRDNET_DIR)
    BIRDNET_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import birdnet

        birdnet.load("acoustic", "2.4", "tf", precision="fp16", library="litert")
        if BIRDNET_FILE.is_file():
            return f"DOWNLOADED & READY ({BIRDNET_FILE.stat().st_size / 1e6:.1f} MB)"
        return "INITIALISED (package cache ready)"
    except Exception as exc:
        return f"FAILED ({type(exc).__name__}: {exc})"


def ensure_megadetector(online: bool) -> str:
    if importlib.util.find_spec("ultralytics") is None:
        return "MISSING PACKAGE (install requirements.txt inside .venv)"
    if MD_FILE.is_file() and MD_FILE.stat().st_size > 10_000_000:
        return f"READY ({MD_FILE.stat().st_size / 1e6:.1f} MB cached)"
    if not online:
        return "OFFLINE (cannot download 49.2 MB MegaDetector V6 weights)"
    print("[ARANYA] Downloading MegaDetector V6 weights (~49 MB) from Zenodo...", flush=True)
    try:
        rc = subprocess.call([sys.executable, str(REPO / "scripts" / "download_megadetector_weights.py")], cwd=str(REPO))
        if rc == 0 and MD_FILE.is_file():
            return f"DOWNLOADED & READY ({MD_FILE.stat().st_size / 1e6:.1f} MB)"
        return "FAILED (retry later or check internet access to zenodo.org)"
    except Exception as exc:
        return f"FAILED ({type(exc).__name__}: {exc})"


def main() -> int:
    check_only = "--check-only" in sys.argv
    birdnet_ok = BIRDNET_FILE.is_file() and importlib.util.find_spec("birdnet") is not None
    md_ok = MD_FILE.is_file() and importlib.util.find_spec("ultralytics") is not None

    if birdnet_ok and md_ok and not check_only:
        print("  BirdNET v2.4 FP16:  READY (cached)")
        print("  MegaDetector V6:    READY (cached)")
        print(f"  BioCLIP 2:          {'READY' if BIOCLIP_FILE.is_file() else 'DEFERRED (optional; >=4 GB free RAM)'}")
        return 0

    online = check_internet()
    print(f"  Internet access:    {'ONLINE' if online else 'OFFLINE (precomputed demos still work)'}")
    if check_only:
        print(f"  BirdNET v2.4 FP16:  {'READY' if birdnet_ok else 'MISSING WEIGHTS'}")
        print(f"  MegaDetector V6:    {'READY' if md_ok else 'MISSING WEIGHTS'}")
    else:
        print(f"  BirdNET v2.4 FP16:  {ensure_birdnet(online)}")
        print(f"  MegaDetector V6:    {ensure_megadetector(online)}")
    print(f"  BioCLIP 2:          {'READY' if BIOCLIP_FILE.is_file() else 'DEFERRED (optional; >=4 GB free RAM)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
