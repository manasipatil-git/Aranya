# ARANYA Mission 12 — Stage 1.1 CAL / BLIND Partition Audit

- **Reference file inspected (header + `site_id` column index `0` ONLY):** `data/ghost/raw/reference_occupancy.csv`
- **Reference file SHA-256 (unchanged before/after):** `93fcb9fc67d123f4667a9e9eb2506577b3841f2d72dbf3e8b5c46972290c69a9`
- **Columns detected in header:** `['site_id', 'species_id', 'wave', 'occupied']`
- **Explicit `partition`/`split` column present?** **`False`**
- **Structural partition rule:** `reference_occupancy.csv` contains `2400` rows covering **`60` unique `site_id` values** (`40` rows/site = `10` species × `4` waves). Those `60` sites form **`CAL`**; the remaining **`60` sites** present in `sites.csv` and absent from `reference_occupancy.csv` form **`BLIND`**.
- **Occupancy labels (`occupied`, column index `3`) accessed/printed/exported?** **`False`**
- **BLIND ground truth exposed?** **`False`** (absent from supplied archive)
- **Existing Stage 1 outputs modified?** **`False`**
- **Mission 02 modified?** **`False`**

## 1. Partition Counts

| Partition | Sites | Share | Source Basis |
| --- | ---: | ---: | --- |
| `CAL` | **60** | 50.0% | Present in `reference_occupancy.csv` (`site_id` column only) |
| `BLIND` | **60** | 50.0% | Present in `sites.csv`, absent from `reference_occupancy.csv` |
| **Total** | **120** | 100.0% | `0` overlaps, `0` orphans, `1` partition per site |

## 2. Regional Balance Across Partitions (`sites.csv` Metadata Only)

| Region | `CAL` | `BLIND` | Total |
| --- | ---: | ---: | ---: |
| `CENTRAL` | 20 | 20 | 40 |
| `NORTH` | 20 | 20 | 40 |
| `SOUTH` | 20 | 20 | 40 |

## 3. Output

- `outputs/ghost/site_partition_manifest.csv` (`120` rows; columns: `site_id,partition,source_file,source_row_reference`; **zero** occupancy labels).
