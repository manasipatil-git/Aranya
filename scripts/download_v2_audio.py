"""Download BirdCLEF 2024 Western Ghats audio files listed in data/v2/audio_manifest.csv.

Reuses already-downloaded Person 1 recordings from data/audio/sample_audio/ by
copying them (leaving originals strictly untouched) and downloads only missing
files into data/v2/audio_files/ using authenticated Kaggle CLI.

Never downloads the full ~23 GB competition archive.
Writes: outputs/v2/banks/audio_download_log_v2.csv
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

COMPETITION = "birdclef-2024"
REPO = Path(__file__).resolve().parent.parent
MANIFEST_CSV = REPO / "data/v2/audio_manifest.csv"
EXISTING_AUDIO_DIR = REPO / "data/audio/sample_audio"
LOG_OUT = REPO / "outputs/v2/banks/audio_download_log_v2.csv"
MAX_WORKERS = 4
MAX_ATTEMPTS = 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 64), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_one(row: dict) -> dict:
    filename = str(row["filename"]).strip()
    remote_path = str(row["remote_path"]).strip()
    local_path = REPO / str(row["local_path"]).strip()

    if local_path.is_file() and local_path.stat().st_size > 0:
        return {
            "observation_id": row["observation_id"],
            "primary_label": row["primary_label"],
            "filename": filename,
            "local_path": row["local_path"],
            "status": "skipped_exists",
            "size_bytes": local_path.stat().st_size,
            "sha256": sha256_file(local_path),
            "error": "",
        }

    # Reuse existing Person 1 sample recording without modifying original
    existing_path = EXISTING_AUDIO_DIR / filename
    if existing_path.is_file() and existing_path.stat().st_size > 0:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(existing_path, local_path)
        return {
            "observation_id": row["observation_id"],
            "primary_label": row["primary_label"],
            "filename": filename,
            "local_path": row["local_path"],
            "status": "reused_from_person1_sample",
            "size_bytes": local_path.stat().st_size,
            "sha256": sha256_file(local_path),
            "error": "",
        }

    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = local_path.parent / f".tmp_{local_path.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    last_err = ""
    status = "failed"
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            proc = subprocess.run(
                [
                    "kaggle",
                    "competitions",
                    "download",
                    "-c",
                    COMPETITION,
                    "-f",
                    remote_path,
                    "-p",
                    str(tmp_dir),
                    "--force",
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                downloaded = [p for p in tmp_dir.rglob("*") if p.is_file()]
                if not downloaded:
                    last_err = "CLI exited 0 but no file written"
                else:
                    zips = [p for p in downloaded if p.suffix.lower() == ".zip"]
                    if zips:
                        src = zips[0]
                        with zipfile.ZipFile(src, "r") as zf:
                            zf.extractall(tmp_dir)
                        src.unlink()
                        candidates = [
                            p for p in tmp_dir.rglob("*")
                            if p.is_file() and p.suffix.lower() == local_path.suffix.lower()
                        ]
                        if candidates:
                            shutil.move(str(candidates[0]), str(local_path))
                            status = "downloaded_unzipped"
                            last_err = ""
                            break
                        last_err = "ZIP had no expected .ogg"
                    else:
                        audio_hits = [
                            p for p in downloaded
                            if p.suffix.lower() == local_path.suffix.lower()
                        ]
                        shutil.move(str(audio_hits[0] if audio_hits else downloaded[0]), str(local_path))
                        status = "downloaded"
                        last_err = ""
                        break
            else:
                last_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            if attempt < MAX_ATTEMPTS:
                time.sleep(1.5)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    ok = local_path.is_file() and local_path.stat().st_size > 0
    return {
        "observation_id": row["observation_id"],
        "primary_label": row["primary_label"],
        "filename": filename,
        "local_path": row["local_path"],
        "status": status if ok else "failed",
        "size_bytes": local_path.stat().st_size if ok else 0,
        "sha256": sha256_file(local_path) if ok else "",
        "error": last_err,
    }


def main() -> int:
    if not MANIFEST_CSV.is_file():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_CSV}")
    df = pd.read_csv(MANIFEST_CSV)
    rows = df.to_dict(orient="records")
    LOG_OUT.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results = []
    done = 0
    print(f"Fetching {len(rows)} BirdCLEF 2024 recordings ({MAX_WORKERS} workers)...", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(fetch_one, r) for r in rows]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 25 == 0 or res["status"] == "failed" or done == len(rows):
                print(f"  [{done}/{len(rows)}] {res['status']} | {res['filename']}" + (f" -> {res['error']}" if res["error"] else ""), flush=True)

    res_df = pd.DataFrame(results).sort_values(["primary_label", "filename"]).reset_index(drop=True)
    res_df.to_csv(LOG_OUT, index=False)

    dt = time.perf_counter() - t0
    n_ok = int((res_df["status"] != "failed").sum())
    n_fail = int((res_df["status"] == "failed").sum())
    total_mb = res_df["size_bytes"].sum() / (1024**2)
    print(f"\nDone in {dt:.1f}s: {n_ok}/{len(rows)} ok, {n_fail} failed, {total_mb:.2f} MB")
    print("Status breakdown:", res_df["status"].value_counts().to_dict())
    print(f"Saved: {LOG_OUT.relative_to(REPO).as_posix()}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
