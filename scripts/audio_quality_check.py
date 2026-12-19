"""Inspect downloaded BirdCLEF sample recordings and build an audio quality report.

Uses soundfile + numpy + pandas (does NOT alter original audio files).
Checks:
- File existence and readable audio stream
- Format / subtype
- Sampling rate (Hz)
- Duration (seconds)
- Channel count
- Peak amplitude, RMS amplitude, DC offset
- Clipping ratio (samples with |x| >= 0.999)
- Silence ratio (frames/samples with |x| < 1e-4)
- Basic technical usability flag & notes for the Falsification Engine

Outputs:
- outputs/audio/audio_quality_report.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

METADATA_CSV = Path("outputs/audio/audio_metadata.csv")
OUTPUT_CSV = Path("outputs/audio/audio_quality_report.csv")

CLIP_THRESHOLD = 0.999
SILENCE_THRESHOLD = 1e-4
MIN_USABLE_DURATION_SEC = 1.0
MAX_CLIPPING_RATIO = 0.05
MAX_SILENCE_RATIO = 0.95


def inspect_file(path: Path) -> dict:
    info_dict = {
        "file_exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "readable": False,
        "format": None,
        "subtype": None,
        "sample_rate_hz": None,
        "channels": None,
        "frames": None,
        "duration_sec": None,
        "peak_amplitude": None,
        "rms_amplitude": None,
        "dc_offset": None,
        "clipping_ratio": None,
        "silence_ratio": None,
        "is_short_lt_3s": None,
        "is_clipped": None,
        "is_mostly_silent": None,
        "technically_usable": False,
        "quality_flags": "",
        "error": "",
    }
    if not path.exists():
        info_dict["error"] = "file_missing"
        info_dict["quality_flags"] = "missing_file"
        return info_dict

    try:
        info = sf.info(str(path))
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)

        if len(mono) == 0:
            raise ValueError("audio_has_zero_samples")

        peak = float(np.max(np.abs(mono)))
        rms = float(np.sqrt(np.mean(mono ** 2)))
        dc = float(np.mean(mono))
        clip_ratio = float(np.mean(np.abs(audio) >= CLIP_THRESHOLD))
        silence_ratio = float(np.mean(np.abs(mono) < SILENCE_THRESHOLD))
        duration = float(info.duration)

        flags = []
        if duration < MIN_USABLE_DURATION_SEC:
            flags.append("too_short")
        elif duration < 3.0:
            flags.append("short_lt_3s")
        if clip_ratio > MAX_CLIPPING_RATIO:
            flags.append("heavy_clipping")
        elif clip_ratio > 0.001:
            flags.append("minor_clipping")
        if silence_ratio > MAX_SILENCE_RATIO:
            flags.append("mostly_silent")
        if peak < 0.01:
            flags.append("very_quiet")
        if info.channels > 1:
            flags.append("multi_channel")
        if not np.all(np.isfinite(audio)):
            flags.append("non_finite_samples")

        usable = (
            duration >= MIN_USABLE_DURATION_SEC
            and clip_ratio <= MAX_CLIPPING_RATIO
            and silence_ratio <= MAX_SILENCE_RATIO
            and np.all(np.isfinite(audio))
        )

        info_dict.update(
            {
                "readable": True,
                "format": info.format,
                "subtype": info.subtype,
                "sample_rate_hz": int(sr),
                "channels": int(info.channels),
                "frames": int(info.frames),
                "duration_sec": round(duration, 3),
                "peak_amplitude": round(peak, 5),
                "rms_amplitude": round(rms, 5),
                "dc_offset": round(dc, 6),
                "clipping_ratio": round(clip_ratio, 6),
                "silence_ratio": round(silence_ratio, 5),
                "is_short_lt_3s": bool(duration < 3.0),
                "is_clipped": bool(clip_ratio > 0.001),
                "is_mostly_silent": bool(silence_ratio > MAX_SILENCE_RATIO),
                "technically_usable": bool(usable),
                "quality_flags": ";".join(flags) if flags else "ok",
            }
        )
    except Exception as exc:
        info_dict["error"] = f"{type(exc).__name__}: {exc}"
        info_dict["quality_flags"] = "decode_error"

    return info_dict


def main() -> None:
    if not METADATA_CSV.exists():
        raise FileNotFoundError(f"Audio metadata not found: {METADATA_CSV}")

    df = pd.read_csv(METADATA_CSV)
    rows = []
    for _, row in df.iterrows():
        local_path = Path(str(row["local_path"]))
        metrics = inspect_file(local_path)
        rows.append(
            {
                "primary_label": row["primary_label"],
                "common_name": row["common_name"],
                "filename": row["filename"],
                "local_path": local_path.as_posix(),
                **metrics,
            }
        )

    report_df = pd.DataFrame(rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(OUTPUT_CSV, index=False)

    n_ok = int(report_df["readable"].sum())
    n_usable = int(report_df["technically_usable"].sum())
    print(f"Inspected {len(report_df)} files: {n_ok} readable, {n_usable} technically usable.")
    print(
        f"Sample rates (Hz): {sorted(report_df['sample_rate_hz'].dropna().astype(int).unique().tolist())}"
    )
    print(
        f"Channels: {sorted(report_df['channels'].dropna().astype(int).unique().tolist())}"
    )
    print(
        f"Duration (s): min={report_df['duration_sec'].min():.2f}, "
        f"median={report_df['duration_sec'].median():.2f}, "
        f"max={report_df['duration_sec'].max():.2f}"
    )
    print("\nPer-file summary:")
    cols = [
        "primary_label",
        "filename",
        "sample_rate_hz",
        "channels",
        "duration_sec",
        "peak_amplitude",
        "rms_amplitude",
        "clipping_ratio",
        "silence_ratio",
        "technically_usable",
        "quality_flags",
    ]
    print(report_df[cols].to_string(index=False))
    print(f"\nSaved report to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
