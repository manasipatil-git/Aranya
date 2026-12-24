"""Automated tests for Mission 12 Stage 1.1 — CAL / BLIND Partition Boundary."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "ghost"
RAW_REF = REPO / "data" / "ghost" / "raw" / "reference_occupancy.csv"


def test_partition_manifest_disjoint_complete_and_label_free() -> None:
    man_path = OUT_DIR / "site_partition_manifest.csv"
    if not man_path.is_file():
        pytest.skip("Run scripts/run_ghost_stage1_1_partition.py first.")

    df = pd.read_csv(man_path)
    # Exact required schema — NO occupancy or species labels exported!
    assert list(df.columns) == ["site_id", "partition", "source_file", "source_row_reference"]
    assert "occupied" not in " ".join(df.columns).lower()
    assert "species" not in " ".join(df.columns).lower()

    # All 120 sites accounted for, exactly one partition each, zero overlap
    assert len(df) == 120
    assert df["site_id"].nunique() == 120
    assert set(df["partition"].unique()) == {"CAL", "BLIND"}
    cal_ids = set(df[df["partition"] == "CAL"]["site_id"])
    blind_ids = set(df[df["partition"] == "BLIND"]["site_id"])
    assert len(cal_ids & blind_ids) == 0
    assert len(cal_ids) + len(blind_ids) == 120
    assert len(cal_ids) == 60
    assert len(blind_ids) == 60

    # Match sites.csv exactly
    sites = pd.read_csv(REPO / "data" / "ghost" / "raw" / "sites.csv")
    assert set(df["site_id"]) == set(sites["site_id"].str.strip().str.upper())

    # Audit markdown confirms zero label access and unchanged reference SHA-256
    audit_md = (OUT_DIR / "partition_audit.md").read_text(encoding="utf-8")
    assert "False" in audit_md
    ref_sha = hashlib.sha256(RAW_REF.read_bytes()).hexdigest()
    assert ref_sha in audit_md
    assert "occupied" in audit_md

    # Confirm partition.py never references reading row[3] or `occupied` values
    src = (REPO / "src" / "ghost" / "partition.py").read_text(encoding="utf-8")
    assert "row[3]" not in src
    assert "read_csv(ref_path" not in src
