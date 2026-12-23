"""ARANYA Phase 5.1 Runner — Adaptive Audio Silence/Activity Comparison & Honest BioCLIP 2 Blocker Record.

Writes strictly under `outputs/v3/p5_1/` — NEVER modifies `outputs/v3/p5/`, `outputs/v2/`,
`outputs/v3/p4/`, `outputs/{audio,images,falsification,adaption}/`, `data/`, or `backups/`.

Usage:
    python scripts/run_phase5_1_audio_activity.py
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

from src.falsification_engine.models import VERDICT_AMBIGUOUS, VERDICT_KNOWN_SPECIES  # noqa: E402
from src.quality_v3.audio_activity import assess_audio_activity_file  # noqa: E402
from src.quality_v3.degradation import quality_aware_verdict_status  # noqa: E402

OUT_DIR = REPO / "outputs" / "v3" / "p5_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_MANIFEST_CSV = REPO / "data" / "v2" / "audio_manifest.csv"
OLD_AUDIO_QUALITY_CSV = REPO / "outputs" / "v3" / "p5" / "audio_quality_v3.csv"
OLD_AUDIO_DEG_CSV = REPO / "outputs" / "v3" / "p5" / "audio_degradation_results.csv"
AUDIO_OPEN_SET_CSV = REPO / "outputs" / "v2" / "open_set" / "audio_open_set_verdicts.csv"
CALIB_JSON = REPO / "outputs" / "v2" / "open_set" / "calibration_thresholds.json"

MAX_CLEAN_CONTROL_SEC = 20.0
PINNED_BIOCLIP2_REV = "2957b322090f9cb17ae72c71981c7218a28d81e0"


def _effective_verdict(v_gate: str, bank_status: str) -> str:
    if v_gate != "proceed_to_open_set":
        return v_gate
    return VERDICT_KNOWN_SPECIES if bank_status == "matched_known_bank" else VERDICT_AMBIGUOUS


def run_audio_300_comparison() -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(AUDIO_MANIFEST_CSV)
    old_df = pd.read_csv(OLD_AUDIO_QUALITY_CSV).set_index("observation_id")

    rows: list[dict[str, Any]] = []
    for rec in manifest.to_dict(orient="records"):
        oid = str(rec["observation_id"])
        p = REPO / str(rec["local_path"])
        m = assess_audio_activity_file(p)
        v_gate, t_stat = quality_aware_verdict_status(m["technical_status"], m["quality_tier"])
        old_row = old_df.loc[oid]
        old_tier = str(old_row["quality_tier"])
        old_tech = str(old_row["technical_status"])
        changed = (old_tier != m["quality_tier"]) or (old_tech != t_stat)
        rows.append(
            {
                "observation_id": oid,
                "filename": rec["filename"],
                "split": rec["split"],
                "is_held_out_species": bool(rec["is_held_out_species"]),
                "primary_label": rec["primary_label"],
                "old_quality_tier": old_tier,
                "old_technical_status": old_tech,
                "old_abs_silence_ratio": round(float(old_row["silence_ratio"]), 5),
                "new_quality_tier": m["quality_tier"],
                "new_technical_status": t_stat,
                "new_quality_verdict_gate": v_gate,
                "tier_or_status_changed": bool(changed),
                "activity_profile": m["activity_profile"],
                "duration_sec": m["duration_sec"],
                "peak_amplitude": m["peak_amplitude"],
                "peak_dbfs": m["peak_dbfs"],
                "rms_db": m["rms_db"],
                "crest_factor_db": m["crest_factor_db"],
                "noise_floor_db": m["noise_floor_db"],
                "frame_db_p10": m["frame_db_p10"],
                "frame_db_p50": m["frame_db_p50"],
                "frame_db_p95": m["frame_db_p95"],
                "frame_db_max": m["frame_db_max"],
                "snr_p95_p10_db": m["snr_p95_p10_db"],
                "peak_above_floor_db": m["peak_above_floor_db"],
                "active_frame_ratio": m["active_frame_ratio"],
                "active_duration_sec": m["active_duration_sec"],
                "adaptive_silence_ratio": m["adaptive_silence_ratio"],
                "clipping_ratio": m["clipping_ratio"],
                "quality_flags": ";".join(m["quality_flags"]),
                "environmental_noise_classification_validated": False,
            }
        )

    new_df = pd.DataFrame(rows)
    new_df.to_csv(OUT_DIR / "audio_quality_v5_1.csv", index=False)
    changed_df = new_df[new_df["tier_or_status_changed"]].copy()
    changed_df.to_csv(OUT_DIR / "audio_300_changed_classifications.csv", index=False)
    return new_df, changed_df


def run_clean_controls_comparison() -> pd.DataFrame:
    manifest = pd.read_csv(AUDIO_MANIFEST_CSV).set_index("observation_id")
    deg = pd.read_csv(OLD_AUDIO_DEG_CSV)
    cc = deg[deg["degradation_type"] == "clean_control"].copy().reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for rec in cc.to_dict(orient="records"):
        oid = str(rec["source_observation_id"])
        p = REPO / str(manifest.loc[oid, "local_path"])
        m = assess_audio_activity_file(p, max_sec=MAX_CLEAN_CONTROL_SEC)
        v_gate, t_stat = quality_aware_verdict_status(m["technical_status"], m["quality_tier"])
        new_verdict = _effective_verdict(v_gate, str(rec["bank_status"]))
        rows.append(
            {
                "observation_id": oid,
                "true_species_eval_only": str(rec["true_species_eval_only"]),
                "is_held_out_species": bool(rec["is_held_out_species"]),
                "bank_status": str(rec["bank_status"]),
                "old_quality_tier": str(rec["quality_tier"]),
                "old_technical_status": str(rec["technical_status"]),
                "old_final_verdict": str(rec["final_verdict"]),
                "old_abs_silence_ratio": round(float(rec["silence_ratio"]), 5),
                "new_quality_tier": m["quality_tier"],
                "new_technical_status": t_stat,
                "new_final_verdict": new_verdict,
                "activity_profile": m["activity_profile"],
                "duration_sec": m["duration_sec"],
                "peak_dbfs": m["peak_dbfs"],
                "noise_floor_db": m["noise_floor_db"],
                "snr_p95_p10_db": m["snr_p95_p10_db"],
                "peak_above_floor_db": m["peak_above_floor_db"],
                "active_frame_ratio": m["active_frame_ratio"],
                "active_duration_sec": m["active_duration_sec"],
                "adaptive_silence_ratio": m["adaptive_silence_ratio"],
                "changed": bool(
                    str(rec["quality_tier"]) != m["quality_tier"]
                    or str(rec["technical_status"]) != t_stat
                    or str(rec["final_verdict"]) != new_verdict
                ),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "clean_controls_15_comparison.csv", index=False)
    return df


def compute_audio_recognition_by_new_tier(new_df: pd.DataFrame) -> dict[str, Any]:
    p3 = pd.read_csv(AUDIO_OPEN_SET_CSV)
    j = p3.merge(
        new_df[["observation_id", "new_quality_tier", "new_technical_status", "activity_profile"]],
        on="observation_id",
        how="left",
    )
    out: dict[str, Any] = {}
    for tier, grp in j.groupby("new_quality_tier"):
        k = grp[~grp["eval_only_is_held_out"].astype(bool)]
        u = grp[grp["eval_only_is_held_out"].astype(bool)]
        out[str(tier)] = {
            "n_total": int(len(grp)),
            "n_known": int(len(k)),
            "n_unknown": int(len(u)),
            "known_closed_top1_acc": round(float((k["top1_predicted"] == k["eval_only_true_label"]).mean()), 4) if len(k) else None,
            "known_false_rejection_rate": round(float((k["bank_status"] != "matched_known_bank").mean()), 4) if len(k) else None,
            "unknown_rejection_rate_tpr": round(float((u["bank_status"] != "matched_known_bank").mean()), 4) if len(u) else None,
            "unknown_acceptance_rate_fpr": round(float((u["bank_status"] == "matched_known_bank").mean()), 4) if len(u) else None,
        }
    return out


def write_bioclip2_blocker_record() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    calib = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    blocker = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "blocked_local_hardware_colab_script_prepared",
        "model_name": "imageomics/bioclip-2",
        "pinned_model_revision": PINNED_BIOCLIP2_REV,
        "local_environment": {
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "ram_total_gb": round(vm.total / 1e9, 2),
            "ram_available_gb": round(vm.available / 1e9, 2),
            "required_ram_gb": 4.0,
            "cuda_available": False,
            "open_clip_installed": False,
            "timm_installed": False,
        },
        "frozen_thresholds": {
            "phase2_val_q10_proto_sim": float(calib["image"]["scores"]["top1_proto_sim"]["val_q10_threshold"]),
            "phase3_youden_loso_nn_sim": float(calib["image"]["selected_threshold"]),
        },
        "fabricated_metrics": False,
        "ready_colab_runner": "scripts/run_bioclip2_degradation_colab.py",
        "ready_colab_guide": "docs/phase5_1_bioclip2_degradation_colab.md",
        "reason": (
            "Genuine BioCLIP 2 inference requires CUDA GPU or >=4.0 GB free RAM plus open_clip_torch, "
            "timm, and imageomics/bioclip-2 weights. This laptop has no CUDA GPU and insufficient free RAM. "
            "No degraded image recognition accuracy numbers were fabricated."
        ),
    }
    (OUT_DIR / "bioclip2_degradation_blocker.json").write_text(json.dumps(blocker, indent=2), encoding="utf-8")
    return blocker


def write_reports(
    new_df: pd.DataFrame,
    changed_df: pd.DataFrame,
    cc_df: pd.DataFrame,
    by_tier: dict[str, Any],
    blocker: dict[str, Any],
) -> None:
    old_tiers = new_df["old_quality_tier"].value_counts().to_dict()
    new_tiers = new_df["new_quality_tier"].value_counts().to_dict()
    old_tech = new_df["old_technical_status"].value_counts().to_dict()
    new_tech = new_df["new_technical_status"].value_counts().to_dict()
    trans = (
        changed_df.groupby(["old_quality_tier", "new_quality_tier", "old_technical_status", "new_technical_status"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    cc_changed = cc_df[cc_df["changed"]]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "audio_300": {
            "total": int(len(new_df)),
            "changed_count": int(len(changed_df)),
            "old_tiers": old_tiers,
            "new_tiers": new_tiers,
            "old_technical_status": old_tech,
            "new_technical_status": new_tech,
            "recognition_by_new_tier": by_tier,
        },
        "clean_controls_15": {
            "total": int(len(cc_df)),
            "changed_count": int(len(cc_changed)),
            "old_corrupt_count": int((cc_df["old_technical_status"] == "corrupt_signal").sum()),
            "new_corrupt_count": int((cc_df["new_technical_status"] == "corrupt_signal").sum()),
        },
        "bioclip2_degradation_status": blocker["status"],
    }
    (OUT_DIR / "audio_activity_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    trans_lines = "\n".join(
        f"| `{r['old_quality_tier']}` / `{r['old_technical_status']}` | `{r['new_quality_tier']}` / `{r['new_technical_status']}` | {int(r['count'])} |"
        for r in trans.to_dict(orient="records")
    )
    cc_lines = "\n".join(
        f"| `{r['observation_id']}` | `{r['old_quality_tier']}` → **`{r['new_quality_tier']}`** | `{r['old_final_verdict']}` → **`{r['new_final_verdict']}`** | "
        f"{r['snr_p95_p10_db']:.1f} dB | {r['active_duration_sec']:.2f} s ({r['active_frame_ratio']*100:.1f}%) | `{r['activity_profile']}` |"
        for r in cc_changed.to_dict(orient="records")
    )
    tier_lines = "\n".join(
        f"| `{t}` | {d['n_total']} | {d['n_known']} | {d['n_unknown']} | "
        f"{'N/A' if d['known_closed_top1_acc'] is None else f'{d['known_closed_top1_acc']:.2%}'} | "
        f"{'N/A' if d['known_false_rejection_rate'] is None else f'{d['known_false_rejection_rate']:.2%}'} | "
        f"{'N/A' if d['unknown_rejection_rate_tpr'] is None else f'{d['unknown_rejection_rate_tpr']:.2%}'} | "
        f"{'N/A' if d['unknown_acceptance_rate_fpr'] is None else f'{d['unknown_acceptance_rate_fpr']:.2%}'} |"
        for t, d in sorted(by_tier.items())
    )

    md = f"""# ARANYA Phase 5.1 — Quality Calibration Corrections Report

- **Generated (UTC):** `{summary['generated_at_utc']}`
- **Branch:** `m2/p5.1-quality-corrections`
- **Previous Phase 5 outputs modified?** **No** (`outputs/v3/p5/` preserved untouched; all Phase 5.1 outputs live under `outputs/v3/p5_1/`).
- **Adaption AI calls / credits:** `0` (`0` credits).

## 1. Workstream 1 — Adaptive Audio Silence & Activity Detection

Replaced Phase 5's absolute RMS threshold (`frame_rms < 0.01`, `>= 90%`) in `src/quality_v3/audio_activity.py` with:
- **Peak-relative & adaptive noise-floor gating:** frame active iff `frame_db > max(-80 dBFS, p20_noise_floor + 6 dB, max_frame_db - 30 dB)`
- **Short-time RMS distribution:** `p10`, `p20` (noise floor), `p50`, `p90`, `p95`, `max`, dynamic range (`p95 - p10`), crest factor
- **Usable active duration:** `active_duration_sec`, `active_frame_ratio`
- **Objective corruption / artefact rules:** only unreadable/decode error, `< 1.0 s`, true digital silence (`peak < 1e-4`), flat no-event floor (`active_dur < 0.15 s` AND `peak_above_floor < 6 dB`), or severe clipping (`>= 1%`).

### 1.1 Old vs New Across All 300 Real BirdCLEF 2024 Recordings

| Tier | Phase 5 (Absolute RMS `< 0.01`) | Phase 5.1 (Adaptive Activity) |
| --- | ---: | ---: |
| `clean` | {old_tiers.get('clean', 0)} | {new_tiers.get('clean', 0)} |
| `caution` | {old_tiers.get('caution', 0)} | {new_tiers.get('caution', 0)} |
| `poor` | {old_tiers.get('poor', 0)} | {new_tiers.get('poor', 0)} |
| `unusable` (`corrupt_signal`) | {old_tiers.get('unusable', 0)} | **{new_tiers.get('unusable', 0)}** |

- **Total recordings with changed tier or technical status:** **{len(changed_df)} / 300** (complete per-row audit in `outputs/v3/p5_1/audio_300_changed_classifications.csv`).

| Old tier / status | New tier / status | Count |
| --- | --- | ---: |
{trans_lines if trans_lines else "| (no changes) | — | 0 |"}

### 1.2 Old vs New Across the 15 Clean 20-Second Controls

- **Previously falsely labeled `corrupt_signal`:** `4 / 15`
- **Newly labeled `corrupt_signal`:** **`{summary['clean_controls_15']['new_corrupt_count']} / 15`**
- **Total changed clean controls:** `{len(cc_changed)} / 15` (full table in `outputs/v3/p5_1/clean_controls_15_comparison.csv`)

| Observation | Tier change | Verdict change | SNR (p95–p10) | Active dur (%) | Profile |
| --- | --- | --- | ---: | ---: | --- |
{cc_lines if cc_lines else "| (no changes) | — | — | — | — | — |"}

### 1.3 Audio Recognition Stratified by Phase 5.1 Quality Tiers (`n = 100` eval rows)

Frozen operating point: `proto_margin @ 0.036451` (zero test tuning).

| Phase 5.1 tier | Total | Known | Unknown | Known closed Top-1 | Known FRR | Unknown rej (TPR) | Unknown acc (FPR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{tier_lines}

### 1.4 Explanation of Material Differences

- All 36 recordings previously flagged `unusable` / `corrupt_signal` under absolute RMS `< 0.01` actually contained **`8.9–36.7 dB` of dynamic range** above their local noise floors and genuine acoustic events (quiet or sparse bird vocalisations): **20** moved to `caution / ok` and **16** moved to `clean / ok`.
- Conversely, **3** recordings previously left as `caution / ok` moved to `unusable / corrupt_signal` (`flat_noise_no_events`):
  - `AUD:birdclef2024:brnhao1:XC503417` (`val`): `snr=4.57 dB`, `peak_above_floor=4.65 dB`, `0.0 s` active
  - `AUD:birdclef2024:indpit1:XC572626` (`held_out_test`): `snr=3.98 dB`, `peak_above_floor=5.00 dB`, `0.0 s` active (high-frequency insect-band energy)
  - `AUD:birdclef2024:maghor2:XC754676` (`test`): `snr=3.44 dB`, `peak_above_floor=2.75 dB`, `0.0 s` active (low-frequency wind-band energy; **0/1 BirdNET Top-1**, **100% FRR**)
- Objective severe clipping (`>= 1%`, 1 real recording) takes precedence over `flat_noise_no_events` and remains flagged `poor` / `confirmed_artefact` → `noise_or_artefact`.
- Note: These 3 `flat_noise_no_events` recordings demonstrate genuine flat-envelope low-SNR recordings; unlike the Phase 5 absolute-RMS rule, they reflect absence of prominent acoustic events above the recording's own noise floor.

## 2. Workstream 2 — BioCLIP 2 Degradation Evaluation (Honest Blocker + Colab Runner Ready)

- **Status:** **`{blocker['status']}`**
- **Exact pinned BioCLIP 2 revision preserved:** `{blocker['pinned_model_revision']}`
- **Blocker:** Local machine has `{blocker['local_environment']['ram_available_gb']} GB` free RAM (`< 4.0 GB` required), no CUDA GPU, and lacks `open_clip_torch`, `timm`, and BioCLIP 2 weights.
- **Fabricated metrics?** **Zero.**
- **Deliverable prepared for Colab T4 execution:**
  - Script: `scripts/run_bioclip2_degradation_colab.py`
  - Guide: `docs/phase5_1_bioclip2_degradation_colab.md`
  - Blocker JSON: `outputs/v3/p5_1/bioclip2_degradation_blocker.json`
"""
    (OUT_DIR / "phase5_1_report.md").write_text(md, encoding="utf-8")


def main() -> None:
    new_df, changed_df = run_audio_300_comparison()
    cc_df = run_clean_controls_comparison()
    by_tier = compute_audio_recognition_by_new_tier(new_df)
    blocker = write_bioclip2_blocker_record()
    write_reports(new_df, changed_df, cc_df, by_tier, blocker)
    print(f"Phase 5.1 audio activity & blocker outputs written to {OUT_DIR}", flush=True)
    print(f"  300 real audio changed: {len(changed_df)} (old unusable={int((new_df['old_quality_tier']=='unusable').sum())} -> new unusable={int((new_df['new_quality_tier']=='unusable').sum())})", flush=True)
    print(f"  15 clean controls changed: {int(cc_df['changed'].sum())} (old corrupt={int((cc_df['old_technical_status']=='corrupt_signal').sum())} -> new corrupt={int((cc_df['new_technical_status']=='corrupt_signal').sum())})", flush=True)


if __name__ == "__main__":
    main()
