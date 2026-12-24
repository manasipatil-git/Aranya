"""ARANYA dependency, model, dataset, and hardware verification script.

    python scripts/verify_environment.py
    python scripts/verify_environment.py --json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CORE_PACKAGES = ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "soundfile", "PIL", "requests", "pytest"]
UI_PACKAGES = ["streamlit", "plotly"]
LIVE_ML_PACKAGES = ["birdnet", "torch", "ultralytics"]
OPTIONAL_PACKAGES = ["open_clip", "timm", "ftfy"]

EXPECTED_MODEL_SHA256 = {
    "models_cache/birdnet/acoustic-models/v2.4/tf/model-fp16.tflite": "5C64BA3FFAB264CCBFAFE784896392051A86BE63B0CC507E7683DB7DF114546B",
    "models_cache/megadetector/MDV6-yolov9-c.pt": "DAA6CD5D2E3FD52754889CD9C702F73C0349A8388318952E6EAF83E0667543E4",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def check_packages(names: list[str]) -> dict[str, bool]:
    return {name: importlib.util.find_spec(name) is not None for name in names}


def collect_report() -> dict:
    py_ver = sys.version.split()[0]
    py_ok = sys.version_info >= (3, 11)

    ram_total_gb, ram_avail_gb = None, None
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_avail_gb = round(vm.available / (1024**3), 2)
    except Exception:
        pass

    disk = shutil.disk_usage(REPO)
    disk_free_gb = round(disk.free / (1024**3), 2)

    node_bin = shutil.which("node")
    npm_bin = shutil.which("npm")
    frontend_dist = (REPO / "frontend" / "dist" / "index.html").is_file()

    models = {}
    for rel, expected in EXPECTED_MODEL_SHA256.items():
        p = REPO / rel
        if p.is_file():
            actual = sha256_file(p)
            models[rel] = {
                "present": True,
                "size_mb": round(p.stat().st_size / 1e6, 2),
                "sha256": actual,
                "checksum_ok": actual == expected,
            }
        else:
            models[rel] = {"present": False, "size_mb": 0, "sha256": None, "checksum_ok": False}

    bioclip_p = REPO / "models_cache" / "bioclip-2" / "open_clip_model.safetensors"
    models["models_cache/bioclip-2/open_clip_model.safetensors"] = {
        "present": bioclip_p.is_file(),
        "optional": True,
        "size_mb": round(bioclip_p.stat().st_size / 1e6, 2) if bioclip_p.is_file() else 0,
    }

    datasets = {
        "frontend/public/data/mission02/records.json": (REPO / "frontend/public/data/mission02/records.json").is_file(),
        "frontend/public/data/manifest.json": (REPO / "frontend/public/data/manifest.json").is_file(),
        "outputs/v2/banks/audio_species_bank.npz": (REPO / "outputs/v2/banks/audio_species_bank.npz").is_file(),
        "outputs/v2/banks/image_species_bank.npz": (REPO / "outputs/v2/banks/image_species_bank.npz").is_file(),
        "data/v2/audio_files": (REPO / "data/v2/audio_files").is_dir() and any((REPO / "data/v2/audio_files").rglob("*.ogg")),
        "data/images/raw": (REPO / "data/images/raw").is_dir() and any((REPO / "data/images/raw").rglob("*.jpg")),
        "data/ghost/raw": (REPO / "data/ghost/raw").is_dir() and any((REPO / "data/ghost/raw").glob("*.csv")),
    }

    return {
        "os": platform.platform(),
        "python_executable": sys.executable,
        "python_version": py_ver,
        "python_ok": py_ok,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "disk_free_gb": disk_free_gb,
        "node_available": node_bin is not None,
        "npm_available": npm_bin is not None,
        "frontend_dist_built": frontend_dist,
        "core_packages": check_packages(CORE_PACKAGES),
        "ui_packages": check_packages(UI_PACKAGES),
        "live_ml_packages": check_packages(LIVE_ML_PACKAGES),
        "optional_packages": check_packages(OPTIONAL_PACKAGES),
        "models": models,
        "datasets": datasets,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    args = parser.parse_args()
    rep = collect_report()

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print("ARANYA Environment Verification")
        print("=" * 48)
        print(f"OS:           {rep['os']}")
        print(f"Python:       {rep['python_version']} ({'OK' if rep['python_ok'] else 'NEEDS 3.11+'}) — {rep['python_executable']}")
        print(f"RAM:          {rep['ram_available_gb']} GB free / {rep['ram_total_gb']} GB total")
        print(f"Disk free:    {rep['disk_free_gb']} GB")
        print(f"Node / npm:   {'OK' if rep['node_available'] and rep['npm_available'] else 'MISSING'} | dist built: {rep['frontend_dist_built']}")
        for grp in ("core_packages", "ui_packages", "live_ml_packages", "optional_packages"):
            missing = [k for k, v in rep[grp].items() if not v]
            print(f"{grp:<18} {'ALL OK' if not missing else 'missing: ' + ', '.join(missing)}")
        print("\nModels:")
        for rel, info in rep["models"].items():
            tag = "OK (SHA-256 verified)" if info.get("checksum_ok") else ("OPTIONAL/MISSING" if info.get("optional") else ("CHECKSUM MISMATCH" if info["present"] else "MISSING"))
            print(f"  {Path(rel).name:<28} {tag}")
        print("\nDatasets / Exports:")
        for rel, ok in rep["datasets"].items():
            print(f"  {rel:<48} {'PRESENT' if ok else 'MISSING (optional/external)'}")

    core_ok = rep["python_ok"] and all(rep["core_packages"].values())
    return 0 if core_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
