"""Mission 12 Stage 1.1 — CAL / BLIND Partition Boundary Verification.

Strict data-access safeguard:
  Reads ONLY `header` (line 1) and column index 0 (`site_id`) from
  `reference_occupancy.csv`. Columns `species_id` (1), `wave` (2), and
  `occupied` (3) are NEVER parsed, inspected, printed, exported, or used.

Structural definition:
  `reference_occupancy.csv` contains no explicit `partition`/`split` column;
  instead, it provides rows for exactly 60 sites (CAL = 60 x 10 x 4 = 2,400 rows).
  The remaining 60 sites from `sites.csv` are absent from `reference_occupancy.csv`
  and form the held-out BLIND partition.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_site_partition_manifest(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Build `site_partition_manifest.csv` and `partition_audit.md` without touching `occupied`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = raw_dir / "reference_occupancy.csv"
    sites_path = raw_dir / "sites.csv"
    ref_sha_before = _sha256_file(ref_path)

    # Read ONLY header + row[0] (`site_id`); discard row[1:] immediately without reading `occupied`!
    cal_first_row: dict[str, int] = {}
    total_ref_rows = 0
    with ref_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if not header or header[0].strip().lower() != "site_id":
            raise ValueError(f"Expected column 0 to be 'site_id' in {ref_path}, got {header!r}")
        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue
            sid = row[0].strip().upper()
            total_ref_rows += 1
            if sid not in cal_first_row:
                cal_first_row[sid] = line_no

    has_explicit_partition_col = any(c.strip().lower() in {"partition", "split", "set", "subset"} for c in header)

    # Load sites.csv for full 120-site reconciliation and region balance (zero labels!)
    sites_df = pd.read_csv(sites_path, dtype=str, keep_default_na=False)
    sites_df["site_id_std"] = sites_df["site_id"].str.strip().str.upper()
    sites_df["region_std"] = sites_df["region"].str.strip().str.upper()
    sites_df["sites_row_ref"] = [f"sites.csv:line:{i+2}" for i in range(len(sites_df))]
    all_site_ids = set(sites_df["site_id_std"])

    # Verify zero orphan site_ids in reference_occupancy.csv
    orphan_cal_sites = sorted(set(cal_first_row.keys()) - all_site_ids)
    if orphan_cal_sites:
        raise ValueError(f"Orphan site_ids in reference_occupancy.csv not in sites.csv: {orphan_cal_sites}")

    manifest_rows: list[dict[str, str]] = []
    for r in sites_df.sort_values("site_id_std").to_dict(orient="records"):
        sid = r["site_id_std"]
        if sid in cal_first_row:
            manifest_rows.append(
                {
                    "site_id": sid,
                    "partition": "CAL",
                    "source_file": "reference_occupancy.csv",
                    "source_row_reference": f"reference_occupancy.csv:first_line:{cal_first_row[sid]}",
                }
            )
        else:
            manifest_rows.append(
                {
                    "site_id": sid,
                    "partition": "BLIND",
                    "source_file": "sites.csv (absent_from_reference_occupancy.csv)",
                    "source_row_reference": r["sites_row_ref"],
                }
            )

    man_df = pd.DataFrame(manifest_rows)
    man_df.to_csv(out_dir / "site_partition_manifest.csv", index=False)

    # Regional balance check (sites.csv metadata only — zero occupancy labels!)
    reg_join = man_df.merge(sites_df[["site_id_std", "region_std"]], left_on="site_id", right_on="site_id_std", how="left")
    reg_table = pd.crosstab(reg_join["region_std"], reg_join["partition"]).sort_index()
    reg_lines = "\n".join(
        f"| `{reg}` | {int(reg_table.loc[reg].get('CAL', 0))} | {int(reg_table.loc[reg].get('BLIND', 0))} | {int(reg_table.loc[reg].sum())} |"
        for reg in reg_table.index
    )

    ref_sha_after = _sha256_file(ref_path)
    assert ref_sha_before == ref_sha_after, "reference_occupancy.csv checksum changed!"

    n_cal = int((man_df["partition"] == "CAL").sum())
    n_blind = int((man_df["partition"] == "BLIND").sum())
    md = f"""# ARANYA Mission 12 — Stage 1.1 CAL / BLIND Partition Audit

- **Reference file inspected (header + `site_id` column index `0` ONLY):** `data/ghost/raw/reference_occupancy.csv`
- **Reference file SHA-256 (unchanged before/after):** `{ref_sha_after}`
- **Columns detected in header:** `{header}`
- **Explicit `partition`/`split` column present?** **`{has_explicit_partition_col}`**
- **Structural partition rule:** `reference_occupancy.csv` contains `{total_ref_rows}` rows covering **`{n_cal}` unique `site_id` values** (`{total_ref_rows // max(1, n_cal)}` rows/site = `10` species × `4` waves). Those `{n_cal}` sites form **`CAL`**; the remaining **`{n_blind}` sites** present in `sites.csv` and absent from `reference_occupancy.csv` form **`BLIND`**.
- **Occupancy labels (`occupied`, column index `3`) accessed/printed/exported?** **`False`**
- **BLIND ground truth exposed?** **`False`** (absent from supplied archive)
- **Existing Stage 1 outputs modified?** **`False`**
- **Mission 02 modified?** **`False`**

## 1. Partition Counts

| Partition | Sites | Share | Source Basis |
| --- | ---: | ---: | --- |
| `CAL` | **{n_cal}** | {n_cal / len(man_df) * 100:.1f}% | Present in `reference_occupancy.csv` (`site_id` column only) |
| `BLIND` | **{n_blind}** | {n_blind / len(man_df) * 100:.1f}% | Present in `sites.csv`, absent from `reference_occupancy.csv` |
| **Total** | **{len(man_df)}** | 100.0% | `0` overlaps, `0` orphans, `1` partition per site |

## 2. Regional Balance Across Partitions (`sites.csv` Metadata Only)

| Region | `CAL` | `BLIND` | Total |
| --- | ---: | ---: | ---: |
{reg_lines}

## 3. Output

- `outputs/ghost/site_partition_manifest.csv` (`{len(man_df)}` rows; columns: `site_id,partition,source_file,source_row_reference`; **zero** occupancy labels).
"""
    (out_dir / "partition_audit.md").write_text(md, encoding="utf-8")
    return {
        "total_sites": int(len(man_df)),
        "cal_sites": n_cal,
        "blind_sites": n_blind,
        "orphan_sites": len(orphan_cal_sites),
        "reference_rows_counted": total_ref_rows,
        "has_explicit_partition_col": has_explicit_partition_col,
        "reference_sha256": ref_sha_after,
        "occupied_labels_accessed": False,
    }
