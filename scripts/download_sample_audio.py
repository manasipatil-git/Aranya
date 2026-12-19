"""Download individual BirdCLEF 2024 sample recordings using the Kaggle CLI.

Reads data/audio/sample_metadata.csv and downloads ONLY the listed files
(never the full ~23 GB competition archive).

Features:
- Skips files that are already downloaded and non-empty.
- Uses the verified remote path `train_audio/<filename>`.
- Handles Kaggle returning either raw .ogg or zipped .ogg.zip files.
- Logs every attempt, status, file size, and exact error on failure.
- Retries once on failure before continuing to the remaining files.
- Writes:
  - outputs/audio/download_log.csv
  - outputs/audio/audio_metadata.csv  (only successfully downloaded rows)
"""

from pathlib import Path
import shutil
import subprocess
import time
import zipfile
import pandas as pd

COMPETITION = "birdclef-2024"
SAMPLE_CSV = Path("data/audio/sample_metadata.csv")
OUT_AUDIO_DIR = Path("data/audio/sample_audio")
OUT_REPORT_DIR = Path("outputs/audio")
DOWNLOAD_LOG_CSV = OUT_REPORT_DIR / "download_log.csv"
AUDIO_METADATA_CSV = OUT_REPORT_DIR / "audio_metadata.csv"
MAX_ATTEMPTS = 2


def download_one(remote_path: str, local_path: Path) -> tuple[bool, str, str]:
    """Download one file via Kaggle CLI into local_path.

    Returns (success, status, error_message).
    """
    if local_path.exists() and local_path.stat().st_size > 0:
        return True, "skipped_exists", ""

    local_path.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temp folder next to target so Kaggle's flat output doesn't clash
    tmp_dir = local_path.parent / f".tmp_{local_path.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    last_error = ""
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            cmd = [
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
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                downloaded = [p for p in tmp_dir.rglob("*") if p.is_file()]
                if not downloaded:
                    last_error = "CLI exited 0 but no file was written."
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
                        if not candidates:
                            last_error = "ZIP extracted but contained no expected audio file."
                        else:
                            shutil.move(str(candidates[0]), str(local_path))
                            return True, "downloaded_unzipped", ""
                    else:
                        audio_hits = [
                            p for p in downloaded
                            if p.suffix.lower() == local_path.suffix.lower()
                        ]
                        src = audio_hits[0] if audio_hits else downloaded[0]
                        shutil.move(str(src), str(local_path))
                        return True, "downloaded", ""
            else:
                last_error = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()

            if attempt < MAX_ATTEMPTS:
                time.sleep(1.5)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return False, "failed", last_error


def main() -> None:
    if not SAMPLE_CSV.exists():
        raise FileNotFoundError(f"Sample metadata not found: {SAMPLE_CSV}")

    df = pd.read_csv(SAMPLE_CSV)
    OUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    logs = []
    ok_indices = []
    local_rel_paths = []

    print(f"Downloading {len(df)} individual recordings from {COMPETITION}...", flush=True)
    for idx, row in df.iterrows():
        filename = str(row["filename"]).strip()
        remote_path = (
            str(row["remote_path"]).strip()
            if "remote_path" in df.columns and pd.notna(row["remote_path"])
            else f"train_audio/{filename}"
        )
        local_path = OUT_AUDIO_DIR / Path(filename)

        ok, status, err = download_one(remote_path, local_path)
        size_bytes = local_path.stat().st_size if local_path.exists() else 0

        logs.append(
            {
                "primary_label": row["primary_label"],
                "filename": filename,
                "remote_path": remote_path,
                "local_path": local_path.as_posix(),
                "status": status,
                "size_bytes": size_bytes,
                "error": err,
            }
        )

        if ok:
            ok_indices.append(idx)
            local_rel_paths.append(local_path.as_posix())
            print(f"[{idx+1}/{len(df)}] OK ({status}, {size_bytes:,} B): {filename}", flush=True)
        else:
            print(f"[{idx+1}/{len(df)}] FAILED: {filename} -> {err}", flush=True)

    log_df = pd.DataFrame(logs)
    log_df.to_csv(DOWNLOAD_LOG_CSV, index=False)

    ok_df = df.loc[ok_indices].copy()
    ok_df["local_path"] = local_rel_paths
    ok_df.to_csv(AUDIO_METADATA_CSV, index=False)

    n_ok = len(ok_indices)
    n_fail = len(df) - n_ok
    total_mb = log_df.loc[log_df["status"] != "failed", "size_bytes"].sum() / (1024 ** 2)
    print(f"\nDone: {n_ok}/{len(df)} succeeded, {n_fail} failed. Total size: {total_mb:.2f} MB")
    print(f"Download log saved to: {DOWNLOAD_LOG_CSV}")
    print(f"Audio metadata saved to: {AUDIO_METADATA_CSV}")


if __name__ == "__main__":
    main()
