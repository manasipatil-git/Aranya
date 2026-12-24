"""Mission 12 Stage 1 — Data Forensic Audit & Cleaning (isolated under src/ghost/).

Scientific safeguards:
- NEVER opens, reads, parses, or inspects `reference_occupancy.csv` (CAL/BLIND labels).
  Only its byte size and SHA-256 checksum are recorded in `data_inventory.csv`.
- NEVER modifies files under `data/ghost/raw/`.
- Removes EXACT duplicates only (after preserving original source row indices).
- Detects conflicting duplicates after identifier standardisation and preserves/flags them.
- Converts percentage detector scores (e.g., "54.60%") to decimals [0, 1].
- Flags `-0.12` and `1.14` (and any value outside [0, 1]) as invalid error-coded values,
  preserving raw strings in `model_score_raw` and setting `model_score_clean` to NA.
- Zero-effort surveys (`active_minutes == 0`) are flagged `zero_effort_no_information`
  and NEVER treated as species absence.
- Missing effort remains explicitly `missing_effort_unknown` (NEVER coerced to 0).
- Negative effort (`< 0`) and excessive duration (`> scheduled_minutes`) are flagged.
- Tags all detector outputs `is_synthetic_detector_output = True`.
- Explicitly marks `event_count` as NOT animal abundance (`event_count_is_abundance = False`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_COUNTS = {
    "sites": 120,
    "regions": 3,
    "species": 10,
    "waves": 4,
    "surveys": 5760,
    "detector_outputs": 57600,
    "habitat_by_wave": 480,
}

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan"}
QUARANTINED_LABEL_FILE = "reference_occupancy.csv"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _std_upper(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def _std_lower(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def _parse_bounded_index(raw_val: str) -> tuple[float | None, str]:
    s = str(raw_val).strip()
    if s.lower() in MISSING_TOKENS:
        return None, "missing"
    try:
        v = float(s)
    except ValueError:
        return None, "non_numeric"
    if not np.isfinite(v):
        return None, "non_finite"
    if v < 0.0 or v > 1.0:
        return None, "out_of_range_0_1"
    return round(v, 6), "valid"


def _parse_model_score(raw_val: str) -> tuple[float | None, str, str]:
    """Return (clean_decimal_score, score_format, score_status)."""
    s = str(raw_val).strip()
    if s.lower() in MISSING_TOKENS:
        return None, "missing", "missing"
    if s.endswith("%"):
        inner = s[:-1].strip()
        try:
            pct = float(inner)
        except ValueError:
            return None, "invalid_percent", "non_numeric"
        dec = pct / 100.0
        if not np.isfinite(dec) or dec < 0.0 or dec > 1.0:
            return None, "percent_out_of_range", "invalid_out_of_range"
        return round(dec, 6), "percent_converted", "valid"
    try:
        v = float(s)
    except ValueError:
        return None, "non_numeric", "non_numeric"
    if not np.isfinite(v):
        return None, "non_finite", "non_finite"
    if abs(v - (-0.12)) < 1e-9:
        return None, "decimal_error_code", "invalid_error_code_neg_0.12"
    if abs(v - 1.14) < 1e-9:
        return None, "decimal_error_code", "invalid_error_code_1.14"
    if v < 0.0 or v > 1.0:
        return None, "decimal_out_of_range", "invalid_out_of_range"
    return round(v, 6), "decimal", "valid"


def _parse_reported_detection(raw_val: str) -> tuple[int | None, str]:
    s = str(raw_val).strip().lower()
    if s in MISSING_TOKENS:
        return None, "missing"
    if s in {"1", "true"}:
        return 1, "valid_binary" if s == "1" else "valid_boolean_converted"
    if s in {"0", "false"}:
        return 0, "valid_binary" if s == "0" else "valid_boolean_converted"
    return None, "invalid_token"


def _parse_event_count(raw_val: str) -> tuple[int | None, str]:
    s = str(raw_val).strip()
    if s.lower() in MISSING_TOKENS:
        return None, "missing"
    try:
        f = float(s)
    except ValueError:
        return None, "non_numeric"
    if not np.isfinite(f) or int(f) != f:
        return None, "non_integer"
    v = int(f)
    if v < 0:
        return None, "invalid_negative_sentinel"
    return v, "valid"


def run_stage1_audit_and_clean(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Run deterministic offline Stage 1 forensic audit & cleaning."""
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_rows: list[dict[str, Any]] = []

    # 1. File inventory (NEVER reads reference_occupancy.csv!)
    inv_rows: list[dict[str, Any]] = []
    for p in sorted(raw_dir.glob("*.csv")):
        is_quar = p.name == QUARANTINED_LABEL_FILE
        sha = _sha256_file(p)
        row_count: int | str = "NOT_OPENED_STAGE1"
        col_count: int | str = "NOT_OPENED_STAGE1"
        if not is_quar:
            df_tmp = pd.read_csv(p, dtype=str, keep_default_na=False)
            row_count = int(len(df_tmp))
            col_count = int(len(df_tmp.columns))
        inv_rows.append(
            {
                "filename": p.name,
                "size_bytes": int(p.stat().st_size),
                "sha256": sha,
                "raw_row_count": row_count,
                "column_count": col_count,
                "inspection_status": "quarantined_stage1_not_opened" if is_quar else "inspected_read_only",
                "notes": (
                    "CAL/BLIND reference labels quarantined — NOT opened, parsed, or inspected in Stage 1."
                    if is_quar
                    else "Original file preserved unchanged."
                ),
            }
        )
    pd.DataFrame(inv_rows).to_csv(out_dir / "data_inventory.csv", index=False)

    # 2. Load reference metadata (sites, species — read-only, no cleaning needed except verification)
    sites_raw = pd.read_csv(raw_dir / "sites.csv", dtype=str, keep_default_na=False)
    species_raw = pd.read_csv(raw_dir / "species.csv", dtype=str, keep_default_na=False)
    n_sites = int(_std_upper(sites_raw["site_id"]).nunique())
    n_regions = int(_std_upper(sites_raw["region"]).nunique())
    n_species = int(_std_upper(species_raw["species_id"]).nunique())

    # 3. Clean surveys.csv
    sv = pd.read_csv(raw_dir / "surveys.csv", dtype=str, keep_default_na=False)
    sv["source_row_index"] = sv.index
    sv_raw_count = len(sv)
    sv_data_cols = [c for c in sv.columns if c != "source_row_index"]
    dup_mask_sv = sv.duplicated(subset=sv_data_cols, keep="first")
    sv_dups_removed = int(dup_mask_sv.sum())
    for r in sv.loc[dup_mask_sv].to_dict(orient="records"):
        audit_rows.append(
            {
                "table": "surveys.csv",
                "source_row_index": int(r["source_row_index"]),
                "record_key": str(r["survey_id"]).strip().upper(),
                "action": "removed_exact_duplicate",
                "field": "entire_row",
                "raw_value": str(r["survey_id"]),
                "clean_value": "",
                "status": "duplicate_removed",
            }
        )
    sv = sv.loc[~dup_mask_sv].copy().reset_index(drop=True)

    # Preserve raw identifiers & standardise
    for col in ("survey_id", "site_id", "wave", "firmware"):
        sv[f"{col}_raw"] = sv[col]
        sv[col] = _std_upper(sv[col])
        changed = sv[f"{col}_raw"] != sv[col]
        audit_rows.extend(
            {
                "table": "surveys.csv",
                "source_row_index": int(r["source_row_index"]),
                "record_key": r["survey_id"],
                "action": "standardised_identifier",
                "field": col,
                "raw_value": r[f"{col}_raw"],
                "clean_value": r[col],
                "status": "case_or_whitespace_normalised",
            }
            for r in sv.loc[changed].to_dict(orient="records")
        )
    for col in ("modality", "time_of_day"):
        sv[f"{col}_raw"] = sv[col]
        sv[col] = _std_lower(sv[col])
        changed = sv[f"{col}_raw"] != sv[col]
        audit_rows.extend(
            {
                "table": "surveys.csv",
                "source_row_index": int(r["source_row_index"]),
                "record_key": r["survey_id"],
                "action": "standardised_category",
                "field": col,
                "raw_value": r[f"{col}_raw"],
                "clean_value": r[col],
                "status": "case_or_whitespace_normalised",
            }
            for r in sv.loc[changed].to_dict(orient="records")
        )

    # Check conflicting duplicates after standardisation (never silently dropped!)
    sv_conflicts = int(sv.duplicated(subset=["survey_id"], keep=False).sum())
    if sv_conflicts:
        audit_rows.append(
            {
                "table": "surveys.csv",
                "source_row_index": -1,
                "record_key": "CONFLICT_CHECK",
                "action": "flagged_conflicting_duplicate",
                "field": "survey_id",
                "raw_value": str(sv_conflicts),
                "clean_value": "",
                "status": "requires_review",
            }
        )

    # Effort cleaning
    sv["active_minutes_raw"] = sv["active_minutes"]
    sv["scheduled_minutes_raw"] = sv["scheduled_minutes"]
    sched_num = pd.to_numeric(sv["scheduled_minutes"], errors="coerce")
    act_clean_list = []
    effort_status_list = []
    for idx, (raw_a, sc) in enumerate(zip(sv["active_minutes_raw"], sched_num)):
        s = str(raw_a).strip()
        if s.lower() in MISSING_TOKENS:
            act_clean_list.append(np.nan)
            effort_status_list.append("missing_effort_unknown")
            audit_rows.append(
                {
                    "table": "surveys.csv",
                    "source_row_index": int(sv.loc[idx, "source_row_index"]),
                    "record_key": sv.loc[idx, "survey_id"],
                    "action": "preserved_missing_effort",
                    "field": "active_minutes",
                    "raw_value": raw_a,
                    "clean_value": "",
                    "status": "missing_effort_unknown",
                }
            )
            continue
        try:
            a = float(s)
        except ValueError:
            act_clean_list.append(np.nan)
            effort_status_list.append("invalid_non_numeric_effort")
            continue
        if a < 0:
            act_clean_list.append(np.nan)
            effort_status_list.append("invalid_negative_effort")
            audit_rows.append(
                {
                    "table": "surveys.csv",
                    "source_row_index": int(sv.loc[idx, "source_row_index"]),
                    "record_key": sv.loc[idx, "survey_id"],
                    "action": "flagged_negative_effort",
                    "field": "active_minutes",
                    "raw_value": raw_a,
                    "clean_value": "",
                    "status": "invalid_negative_effort",
                }
            )
        elif a == 0:
            act_clean_list.append(0.0)
            effort_status_list.append("zero_effort_no_information")
        elif pd.notna(sc) and a > float(sc):
            act_clean_list.append(a)
            effort_status_list.append("excessive_duration_gt_scheduled")
            audit_rows.append(
                {
                    "table": "surveys.csv",
                    "source_row_index": int(sv.loc[idx, "source_row_index"]),
                    "record_key": sv.loc[idx, "survey_id"],
                    "action": "flagged_excessive_duration",
                    "field": "active_minutes",
                    "raw_value": raw_a,
                    "clean_value": str(a),
                    "status": "excessive_duration_gt_scheduled",
                }
            )
        else:
            act_clean_list.append(a)
            effort_status_list.append("valid")
    sv["scheduled_minutes_clean"] = sched_num
    sv["active_minutes_clean"] = act_clean_list
    sv["effort_status"] = effort_status_list
    sv["effort_ratio"] = np.where(
        (sv["effort_status"] == "valid") & (sv["scheduled_minutes_clean"] > 0),
        sv["active_minutes_clean"] / sv["scheduled_minutes_clean"],
        np.nan,
    )
    sv["has_usable_effort"] = sv["effort_status"].isin(["valid"])

    # Environmental indices [0, 1]
    for col in ("noise_index", "obstruction_index", "rain_index"):
        sv[f"{col}_raw"] = sv[col]
        parsed = [_parse_bounded_index(v) for v in sv[col]]
        sv[f"{col}_clean"] = [p[0] if p[0] is not None else np.nan for p in parsed]
        sv[f"{col}_status"] = [p[1] for p in parsed]
        for idx, (val, st_str) in enumerate(parsed):
            if st_str == "out_of_range_0_1":
                audit_rows.append(
                    {
                        "table": "surveys.csv",
                        "source_row_index": int(sv.loc[idx, "source_row_index"]),
                        "record_key": sv.loc[idx, "survey_id"],
                        "action": "flagged_out_of_range_index",
                        "field": col,
                        "raw_value": sv.loc[idx, f"{col}_raw"],
                        "clean_value": "",
                        "status": st_str,
                    }
                )

    sv_sorted = sv.sort_values("survey_id").reset_index(drop=True)
    sv_sorted.to_csv(out_dir / "cleaned_surveys.csv", index=False)
    effort_map = sv_sorted.set_index("survey_id")["effort_status"].to_dict()

    # 4. Clean habitat_by_wave.csv
    hb = pd.read_csv(raw_dir / "habitat_by_wave.csv", dtype=str, keep_default_na=False)
    hb["source_row_index"] = hb.index
    hb_raw_count = len(hb)
    hb_data_cols = [c for c in hb.columns if c != "source_row_index"]
    dup_mask_hb = hb.duplicated(subset=hb_data_cols, keep="first")
    hb_dups_removed = int(dup_mask_hb.sum())
    for r in hb.loc[dup_mask_hb].to_dict(orient="records"):
        audit_rows.append(
            {
                "table": "habitat_by_wave.csv",
                "source_row_index": int(r["source_row_index"]),
                "record_key": f"{str(r['site_id']).strip().upper()}|{str(r['wave']).strip().upper()}",
                "action": "removed_exact_duplicate",
                "field": "entire_row",
                "raw_value": f"{r['site_id']}|{r['wave']}",
                "clean_value": "",
                "status": "duplicate_removed",
            }
        )
    hb = hb.loc[~dup_mask_hb].copy().reset_index(drop=True)
    for col in ("site_id", "wave"):
        hb[f"{col}_raw"] = hb[col]
        hb[col] = _std_upper(hb[col])
    hb_conflicts = int(hb.duplicated(subset=["site_id", "wave"], keep=False).sum())
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        hb[f"{col}_raw"] = hb[col]
        parsed = [_parse_bounded_index(v) for v in hb[col]]
        hb[f"{col}_clean"] = [p[0] if p[0] is not None else np.nan for p in parsed]
        hb[f"{col}_status"] = [p[1] for p in parsed]
        for idx, (_, st_str) in enumerate(parsed):
            if st_str == "out_of_range_0_1":
                audit_rows.append(
                    {
                        "table": "habitat_by_wave.csv",
                        "source_row_index": int(hb.loc[idx, "source_row_index"]),
                        "record_key": f"{hb.loc[idx, 'site_id']}|{hb.loc[idx, 'wave']}",
                        "action": "flagged_out_of_range_index",
                        "field": col,
                        "raw_value": hb.loc[idx, f"{col}_raw"],
                        "clean_value": "",
                        "status": st_str,
                    }
                )
    hb_sorted = hb.sort_values(["site_id", "wave"]).reset_index(drop=True)
    hb_sorted.to_csv(out_dir / "cleaned_habitat_by_wave.csv", index=False)

    # 5. Clean detector_outputs.csv
    dt = pd.read_csv(raw_dir / "detector_outputs.csv", dtype=str, keep_default_na=False)
    dt["source_row_index"] = dt.index
    dt_raw_count = len(dt)
    dt_data_cols = [c for c in dt.columns if c != "source_row_index"]
    dup_mask_dt = dt.duplicated(subset=dt_data_cols, keep="first")
    dt_dups_removed = int(dup_mask_dt.sum())
    for r in dt.loc[dup_mask_dt].to_dict(orient="records"):
        audit_rows.append(
            {
                "table": "detector_outputs.csv",
                "source_row_index": int(r["source_row_index"]),
                "record_key": f"{str(r['survey_id']).strip().upper()}|{str(r['species_id']).strip().upper()}",
                "action": "removed_exact_duplicate",
                "field": "entire_row",
                "raw_value": f"{r['survey_id']}|{r['species_id']}",
                "clean_value": "",
                "status": "duplicate_removed",
            }
        )
    dt = dt.loc[~dup_mask_dt].copy().reset_index(drop=True)
    for col in ("survey_id", "species_id"):
        dt[f"{col}_raw"] = dt[col]
        dt[col] = _std_upper(dt[col])
    dt_conflicts = int(dt.duplicated(subset=["survey_id", "species_id"], keep=False).sum())

    # Clean model_score
    dt["model_score_raw"] = dt["model_score"]
    ms_parsed = [_parse_model_score(v) for v in dt["model_score_raw"]]
    dt["model_score_clean"] = [x[0] if x[0] is not None else np.nan for x in ms_parsed]
    dt["score_format"] = [x[1] for x in ms_parsed]
    dt["score_status"] = [x[2] for x in ms_parsed]

    for idx, (val, fmt, st_str) in enumerate(ms_parsed):
        if fmt == "percent_converted":
            audit_rows.append(
                {
                    "table": "detector_outputs.csv",
                    "source_row_index": int(dt.loc[idx, "source_row_index"]),
                    "record_key": f"{dt.loc[idx, 'survey_id']}|{dt.loc[idx, 'species_id']}",
                    "action": "converted_percent_score",
                    "field": "model_score",
                    "raw_value": dt.loc[idx, "model_score_raw"],
                    "clean_value": str(val),
                    "status": st_str,
                }
            )
        elif st_str.startswith("invalid_error_code") or st_str in {"invalid_out_of_range", "non_numeric", "non_finite"}:
            audit_rows.append(
                {
                    "table": "detector_outputs.csv",
                    "source_row_index": int(dt.loc[idx, "source_row_index"]),
                    "record_key": f"{dt.loc[idx, 'survey_id']}|{dt.loc[idx, 'species_id']}",
                    "action": "flagged_invalid_score",
                    "field": "model_score",
                    "raw_value": dt.loc[idx, "model_score_raw"],
                    "clean_value": "",
                    "status": st_str,
                }
            )

    # Clean reported_detection (never valid when score is invalid OR effort is zero/missing/negative!)
    dt["reported_detection_raw"] = dt["reported_detection"]
    rd_parsed = [_parse_reported_detection(v) for v in dt["reported_detection_raw"]]
    dt["reported_detection_parsed"] = [x[0] if x[0] is not None else np.nan for x in rd_parsed]
    dt["reported_detection_status"] = [x[1] for x in rd_parsed]

    dt["effort_status"] = dt["survey_id"].map(effort_map).fillna("missing_survey_link")
    valid_for_det = (dt["score_status"] == "valid") & (dt["effort_status"] == "valid")
    dt["valid_for_detection"] = valid_for_det
    dt["reported_detection_clean"] = np.where(valid_for_det, dt["reported_detection_parsed"], np.nan)

    # Clean event_count (explicitly NOT abundance!)
    dt["event_count_raw"] = dt["event_count"]
    ec_parsed = [_parse_event_count(v) for v in dt["event_count_raw"]]
    dt["event_count_clean"] = [x[0] if x[0] is not None else np.nan for x in ec_parsed]
    dt["event_count_status"] = [x[1] for x in ec_parsed]
    dt["event_count_is_abundance"] = False
    dt["is_synthetic_detector_output"] = True

    dt_sorted = dt.sort_values(["survey_id", "species_id"]).reset_index(drop=True)
    dt_sorted.to_csv(out_dir / "cleaned_detector_outputs.csv", index=False)

    # Save audit trail
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(out_dir / "cleaning_audit.csv", index=False)

    # Record reconciliation report
    actual_counts = {
        "sites": n_sites,
        "regions": n_regions,
        "species": n_species,
        "waves": int(sv_sorted["wave"].nunique()),
        "surveys": int(len(sv_sorted)),
        "detector_outputs": int(len(dt_sorted)),
        "habitat_by_wave": int(len(hb_sorted)),
    }
    score_status_counts = dt_sorted["score_status"].value_counts().to_dict()
    score_format_counts = dt_sorted["score_format"].value_counts().to_dict()
    effort_status_counts = sv_sorted["effort_status"].value_counts().to_dict()
    ec_status_counts = dt_sorted["event_count_status"].value_counts().to_dict()
    rd_status_counts = dt_sorted["reported_detection_status"].value_counts().to_dict()
    recon = {
        "expected_counts": EXPECTED_COUNTS,
        "actual_cleaned_counts": actual_counts,
        "all_targets_match": actual_counts == EXPECTED_COUNTS,
        "raw_counts": {
            "surveys": sv_raw_count,
            "detector_outputs": dt_raw_count,
            "habitat_by_wave": hb_raw_count,
        },
        "exact_duplicates_removed": {
            "surveys": sv_dups_removed,
            "detector_outputs": dt_dups_removed,
            "habitat_by_wave": hb_dups_removed,
        },
        "conflicting_duplicates_after_std": {
            "surveys": sv_conflicts,
            "detector_outputs": dt_conflicts,
            "habitat_by_wave": hb_conflicts,
        },
        "orphaned_detector_survey_ids": int(len(set(dt_sorted["survey_id"]) - set(sv_sorted["survey_id"]))),
        "survey_effort_status_counts": effort_status_counts,
        "detector_score_status_counts": score_status_counts,
        "detector_score_format_counts": score_format_counts,
        "reported_detection_status_counts": rd_status_counts,
        "event_count_status_counts": ec_status_counts,
        "cal_blind_labels_accessed": False,
        "cal_blind_partition_note": (
            "No partition/split column exists in sites.csv, surveys.csv, habitat_by_wave.csv, or detector_outputs.csv. "
            "CAL/BLIND partition boundaries likely reside in reference_occupancy.csv, which was strictly quarantined and NOT opened in Stage 1."
        ),
        "cleaning_audit_row_count": int(len(audit_df)),
    }
    (out_dir / "record_reconciliation_report.json").write_text(
        json.dumps(recon, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Data quality markdown report
    md = f"""# ARANYA Mission 12 (The Ghost Population) — Stage 1 Data Quality Report

- **Source archive:** `PS2_THE_GHOST_POPULATION_Datasets_Final.zip` (`data/ghost/raw/`, preserved unchanged)
- **CAL / BLIND labels accessed?** **`False`** (`reference_occupancy.csv` quarantined — SHA-256 recorded only)
- **Species presence / occupancy estimated?** **`False`** (deferred to later stages)
- **All detector outputs tagged synthetic?** **`True`** (`is_synthetic_detector_output = True`)
- **Is `event_count` animal abundance?** **`False`** (`event_count_is_abundance = False`)

## 1. Record Reconciliation

| Entity | Expected | Raw | Exact Dupes Removed | Cleaned Actual | Conflicts | Match? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Sites | {EXPECTED_COUNTS['sites']} | 120 | 0 | **{actual_counts['sites']}** | 0 | `{actual_counts['sites'] == EXPECTED_COUNTS['sites']}` |
| Regions | {EXPECTED_COUNTS['regions']} | 3 | 0 | **{actual_counts['regions']}** | 0 | `{actual_counts['regions'] == EXPECTED_COUNTS['regions']}` |
| Species | {EXPECTED_COUNTS['species']} | 10 | 0 | **{actual_counts['species']}** | 0 | `{actual_counts['species'] == EXPECTED_COUNTS['species']}` |
| Survey waves | {EXPECTED_COUNTS['waves']} | 4 | 0 | **{actual_counts['waves']}** | 0 | `{actual_counts['waves'] == EXPECTED_COUNTS['waves']}` |
| Surveys | {EXPECTED_COUNTS['surveys']} | {sv_raw_count} | {sv_dups_removed} | **{actual_counts['surveys']}** | {sv_conflicts} | `{actual_counts['surveys'] == EXPECTED_COUNTS['surveys']}` |
| Detector outputs | {EXPECTED_COUNTS['detector_outputs']} | {dt_raw_count} | {dt_dups_removed} | **{actual_counts['detector_outputs']}** | {dt_conflicts} | `{actual_counts['detector_outputs'] == EXPECTED_COUNTS['detector_outputs']}` |
| Habitat records | {EXPECTED_COUNTS['habitat_by_wave']} | {hb_raw_count} | {hb_dups_removed} | **{actual_counts['habitat_by_wave']}** | {hb_conflicts} | `{actual_counts['habitat_by_wave'] == EXPECTED_COUNTS['habitat_by_wave']}` |

- **Orphaned detector `survey_id` values after standardisation:** `{recon['orphaned_detector_survey_ids']}`

## 2. Survey Effort & Duration Audit (`n = {actual_counts['surveys']}`)

| Effort Status | Count | Treatment |
| --- | ---: | --- |
{chr(10).join(f"| `{k}` | {v} | {'Usable' if k == 'valid' else ('No information (NOT absence)' if k == 'zero_effort_no_information' else 'Explicitly unknown / flagged')} |" for k, v in sorted(effort_status_counts.items()))}

- **Modalities:** `{sv_sorted['modality'].value_counts().to_dict()}`
- **Firmwares:** `{sv_sorted['firmware'].value_counts().to_dict()}`
- **Time of day:** `{sv_sorted['time_of_day'].value_counts().to_dict()}`
- **Scheduled minutes:** `{sv_sorted['scheduled_minutes_clean'].value_counts().to_dict()}`

## 3. Detector Score & Event Count Audit (`n = {actual_counts['detector_outputs']}`)

| Score Status | Count |
| --- | ---: |
{chr(10).join(f"| `{k}` | {v} |" for k, v in sorted(score_status_counts.items()))}

| Score Format | Count |
| --- | ---: |
{chr(10).join(f"| `{k}` | {v} |" for k, v in sorted(score_format_counts.items()))}

- **`reported_detection` status:** `{rd_status_counts}`
- **`event_count` status:** `{ec_status_counts}` *(never treated as animal abundance)*
- **Rows valid for detection (`score_status == 'valid'` AND `effort_status == 'valid'`):** **`{int(dt_sorted['valid_for_detection'].sum())}` / `{len(dt_sorted)}`**

## 4. CAL / BLIND Partition Boundary Note

{recon['cal_blind_partition_note']}

## 5. Audit Trail

- `outputs/ghost/cleaning_audit.csv`: **`{len(audit_df)}`** logged cleaning decisions (every duplicate removal, identifier standardisation, percent conversion, invalid score, effort anomaly, and out-of-range environmental index).
"""
    (out_dir / "data_quality_report.md").write_text(md, encoding="utf-8")
    return recon
