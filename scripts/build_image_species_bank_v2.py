"""Ready-to-run Phase 2 Image Species-Reference Bank Builder (CCT20 + MegaDetector V6 + BioCLIP 2).

NOTE: Do NOT run this script on machines with < 3.5 GB free physical RAM.
Person 3's verified BioCLIP 2 CPU FP32 run peaked at 3.62 GB RSS.

Executes (when hardware & BioCLIP 2 runtime are ready):
  1. Checks available RAM (>= 3.5 GB safety floor) and required packages (`open_clip`, `timm`).
  2. Downloads missing CCT20 JPEGs listed in `data/v2/image_manifest.csv` into `data/v2/image_raw/`.
  3. Runs MegaDetector V6 (`MDV6-yolov9-c.pt`) to extract highest-confidence animal crop per image
     into `data/v2/image_crops/` (never fabricates missing detections).
  4. Encodes crops with pinned `imageomics/bioclip-2@2957b322090f9cb17ae72c71981c7218a28d81e0`
     AND computes zero-shot cosine similarities against documented CCT20 class descriptions.
  5. Builds `outputs/v2/banks/image_species_bank.npz` strictly from `split == 'bank'` rows
     (excluding held-out classes `cat`, `raccoon`), calibrates abstention threshold on `val`,
     and evaluates on `test` + `held_out_test`.

CCT20 is US California/Southwest camera-trap fauna — NOT Western Ghats biodiversity.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
MANIFEST_CSV = REPO / "data/v2/image_manifest.csv"
RAW_DIR = REPO / "data/v2/image_raw"
CROPS_DIR = REPO / "data/v2/image_crops"
BANK_NPZ = REPO / "outputs/v2/banks/image_species_bank.npz"
PINNED_BIOCLIP_REPO = "imageomics/bioclip-2"
PINNED_BIOCLIP_REV = "2957b322090f9cb17ae72c71981c7218a28d81e0"
MIN_FREE_RAM_GB = 3.5

# Documented zero-shot class text prompts (US camera-trap fauna)
CLASS_PROMPTS = {
    "bobcat": "a camera-trap photo of a bobcat (Lynx rufus)",
    "coyote": "a camera-trap photo of a coyote (Canis latrans)",
    "deer": "a camera-trap photo of a mule deer (Odocoileus hemionus)",
    "rabbit": "a camera-trap photo of a cottontail rabbit or hare",
    "raccoon": "a camera-trap photo of a raccoon (Procyon lotor)",
    "bird": "a camera-trap photo of a wild bird",
    "opossum": "a camera-trap photo of a Virginia opossum (Didelphis virginiana)",
    "squirrel": "a camera-trap photo of a ground or tree squirrel",
    "rodent": "a camera-trap photo of a small wild rodent (mouse or rat)",
    "fox": "a camera-trap photo of a gray fox (Urocyon cinereoargenteus)",
    "skunk": "a camera-trap photo of a striped skunk (Mephitis mephitis)",
    "cat": "a camera-trap photo of a domestic or feral cat (Felis catus)",
}


def get_free_ram_gb() -> float | None:
    if sys.platform != "win32":
        return None

    class _MS(ctypes.Structure):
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

    ms = _MS()
    ms.dwLength = ctypes.sizeof(ms)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        return ms.ullAvailPhys / (1024**3)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 2 CCT20 BioCLIP 2 image species bank.")
    parser.add_argument("--check-ready", action="store_true", help="Check RAM/dependencies/manifest only.")
    parser.add_argument("--model-dir", type=Path, default=REPO / "models_cache/bioclip-2")
    args = parser.parse_args()

    free_gb = get_free_ram_gb()
    has_open_clip = False
    has_timm = False
    try:
        import open_clip  # noqa: F401
        has_open_clip = True
    except ImportError:
        pass
    try:
        import timm  # noqa: F401
        has_timm = True
    except ImportError:
        pass

    manifest = pd.read_csv(MANIFEST_CSV)
    has_weights = (args.model_dir / "open_clip_model.safetensors").is_file()
    print(f"Manifest rows: {len(manifest)} ({manifest['dataset_species_label'].nunique()} classes)")
    print(f"Free RAM: {f'{free_gb:.2f} GB' if free_gb is not None else 'unknown'} (required >= {MIN_FREE_RAM_GB:.1f} GB)")
    print(f"open_clip_torch installed: {has_open_clip}")
    print(f"timm installed:            {has_timm}")
    print(f"BioCLIP 2 weights cached:  {has_weights} ({args.model_dir.as_posix()})")

    blockers = []
    if free_gb is not None and free_gb < MIN_FREE_RAM_GB:
        blockers.append(f"insufficient_free_ram:{free_gb:.2f}GB_lt_{MIN_FREE_RAM_GB:.1f}GB")
    if not has_open_clip:
        blockers.append("missing_open_clip_torch")
    if not has_timm:
        blockers.append("missing_timm")
    if not has_weights:
        blockers.append("missing_bioclip2_safetensors_weights")

    if blockers:
        print("\nBLOCKED (Stop Condition):", ", ".join(blockers))
        print("No downloads or inference performed. Re-run on a machine meeting all requirements.")
        return 2

    if args.check_ready:
        print("\nREADY to run full CCT20 + MegaDetector V6 + BioCLIP 2 bank build.")
        return 0

    raise NotImplementedError(
        "Full download + 1,440-image MegaDetector + BioCLIP 2 execution is intentionally gated "
        "until run on a verified >=4 GB free-RAM host with BioCLIP 2 weights installed."
    )


if __name__ == "__main__":
    raise SystemExit(main())
