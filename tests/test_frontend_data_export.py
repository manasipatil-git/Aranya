"""Automated tests for scripts/export_frontend_data.py (Stage 2 read-only JSON exporter)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.export_frontend_data import (
    FORBIDDEN_KEYS,
    GHOST_OUT,
    _assert_no_forbidden_keys,
    _safe_read_csv,
    export_frontend_data,
)

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "frontend" / "public" / "data"

EXPECTED_FILES = [
    "manifest.json",
    "summary.json",
    "evidence.json",
    "cal/trends.json",
    "cal/species.json",
    "cal/ledger.json",
    "cal/ssi.json",
    "cal/expedition.json",
    "blind/trends.json",
    "blind/species.json",
    "blind/ledger.json",
    "blind/ssi.json",
    "blind/expedition.json",
]


def _load(rel: str, root: Path = DATA_DIR) -> Any:
    raw = (root / rel).read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw, f"Non-standard JSON token in {rel}"
    return json.loads(raw)


def test_export_completeness_and_no_forbidden_keys() -> None:
    for rel in EXPECTED_FILES:
        p = DATA_DIR / rel
        assert p.is_file(), f"Missing exported file: {rel}"
        payload = _load(rel)
        _assert_no_forbidden_keys(payload, rel)


def test_cal_blind_separation_and_disjoint_sites() -> None:
    cal_led = _load("cal/ledger.json")
    bl_led = _load("blind/ledger.json")
    cal_exp = _load("cal/expedition.json")
    bl_exp = _load("blind/expedition.json")

    assert cal_led["partition"] == "CAL" and cal_led["record_count"] == 2400
    assert bl_led["partition"] == "BLIND" and bl_led["record_count"] == 2400
    cal_ids = {r["site_id"] for r in cal_led["records"]}
    bl_ids = {r["site_id"] for r in bl_led["records"]}
    assert len(cal_ids) == 60 and len(bl_ids) == 60
    assert len(cal_ids & bl_ids) == 0

    assert {r["site_id"] for r in cal_exp["all_sites"]} == cal_ids
    assert {r["site_id"] for r in bl_exp["all_sites"]} == bl_ids
    assert _load("cal/trends.json")["trends_partition_key"] == "CAL_OOF"
    assert _load("blind/trends.json")["trends_partition_key"] == "BLIND_ESTIMATE_ONLY"


def test_official_expedition_figures_and_no_gps() -> None:
    bl = _load("blind/expedition.json")
    ca = _load("cal/expedition.json")

    assert bl["plan_role"] == "operational_candidate"
    assert bl["n_selected_sites"] == 20
    assert bl["total_cost"] == 30.0
    assert bl["region_counts"] == {"CENTRAL": 5, "NORTH": 8, "SOUTH": 7}
    assert bl["total_eig_current_bits"] == 76.04
    assert bl["never_combine_with_other_partition"] is True
    assert bl["has_gps_coordinates"] is False

    assert ca["plan_role"] == "development_validation_comparison"
    assert ca["n_selected_sites"] == 18
    assert ca["total_cost"] == 30.0
    assert ca["region_counts"] == {"CENTRAL": 4, "NORTH": 10, "SOUTH": 4}
    assert ca["total_eig_current_bits"] == 80.95
    assert ca["never_combine_with_other_partition"] is True
    assert ca["has_gps_coordinates"] is False


def test_source_hashes_and_synthetic_disclosures() -> None:
    manifest = _load("manifest.json")
    assert manifest["reference_occupancy_accessed"] is False
    assert manifest["blind_labels_accessed"] is False
    assert manifest["is_synthetic"] is True
    assert manifest["has_gps_coordinates"] is False
    assert "reference_occupancy.csv" not in manifest["source_files"]
    assert "cleaned_detector_outputs.csv" not in manifest["source_files"]

    # Independently verify SHA-256 of every listed outputs/ghost CSV
    for fname, meta in manifest["source_files"].items():
        if fname == "species.csv":
            p = REPO / "data" / "ghost" / "raw" / fname
            if not p.is_file():
                continue  # optional gitignored raw metadata absent on fresh clone
        else:
            p = GHOST_OUT / fname
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == meta["sha256"], f"SHA-256 mismatch for {fname}"

    ev = _load("evidence.json")
    assert "monitoring_information_caveat" in ev["disclosures"]
    assert "south_extrapolation" in ev["disclosures"]
    assert len(ev["glossary"]) >= 8


def test_missing_values_preserved_as_null() -> None:
    cal_led = _load("cal/ledger.json")
    w0_rows = [r for r in cal_led["records"] if r["wave"] == "W0"]
    assert len(w0_rows) == 600
    assert all(r["p_persistence"] is None for r in w0_rows)
    assert all(r["p_colonisation"] is None for r in w0_rows)
    assert all(r["p_local_extinction"] is None for r in w0_rows)

    bl_tr = _load("blind/trends.json")["occupancy_trends"]
    assert all(r["true_occupancy_rate"] is None for r in bl_tr)


def test_reference_occupancy_access_blocked(tmp_path: Path) -> None:
    fake = tmp_path / "reference_occupancy.csv"
    fake.write_text("site_id,occupied\nSITE-001,1\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="forbidden"):
        _safe_read_csv(fake, {})

    bad = tmp_path / "sneaky.csv"
    bad.write_text("site_id,occupied\nSITE-001,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Forbidden column"):
        _safe_read_csv(bad, {})

    with pytest.raises(ValueError, match="Forbidden key"):
        _assert_no_forbidden_keys({"nested": [{"lat": 12.3}]})
    assert "occupied" in FORBIDDEN_KEYS


def test_deterministic_export_behaviour(tmp_path: Path) -> None:
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    export_frontend_data(out_dir=d1, timestamp_utc="2026-12-24T00:00:00Z")
    export_frontend_data(out_dir=d2, timestamp_utc="2026-12-24T00:00:00Z")
    for rel in EXPECTED_FILES:
        assert (d1 / rel).read_bytes() == (d2 / rel).read_bytes(), f"Non-deterministic output: {rel}"
