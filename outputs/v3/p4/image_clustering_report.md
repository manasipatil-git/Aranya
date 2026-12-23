# ARANYA — Phase 4 Image Clustering Report

- **Dataset:** `cct20_us_california_southwest (NOT Western Ghats)`
- **Model:** `imageomics/bioclip-2@2957b322090f9cb17ae72c71981c7218a28d81e0` (`768`-dim)
- **Synthetic excluded:** `0`
- **Primary algorithm:** `HDBSCAN` `{'min_cluster_size': 5, 'min_samples': 3, 'metric': 'cosine_precomputed'}`
- **Unseen stream (`n=394`):** `12` clusters, `216` noise (`noise_share=0.5482`)
- **Parameter sensitivity (mean ARI vs alternates):** `0.6778` (min `0.6079`)
- **Resampling stability (`25` runs × `80%`):** mean noise consistency = `0.9236`
- **Cluster verdict counts:** `{'ambiguous_insufficient_evidence': 4, 'known_species': 9}` (`candidate_biological_pattern=0`)

> **Zero label leakage:** Dataset labels were NOT used to form clusters, measure stability, run artefact checks, or assign verdicts. Purity and NMI below are computed **strictly post-hoc**.

## Post-Hoc Evaluation Metrics (Unseen Stream)

- **HDBSCAN:** purity (non-noise) = `0.8034`, NMI (all) = `0.3715`, NMI (non-noise) = `0.7137`, noise share = `0.5482`
- **Agglomerative comparator:** purity = `0.3557`, NMI (all) = `0.2815`, noise share = `0.0152`

## Cluster-Level Evidence Summary

| Cluster | Kind | Size | Sources | Unk. Bank % | Persistence | Consistency | Verdict | Failed Gates / Flags |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `-1` | `isolated_outlier` | 216 | 79 | 0.64 | 0.000 | 0.000 | **`ambiguous_insufficient_evidence`** | bank_rejected; min_independent_sources; stable_cluster; sufficient_evidence |
| `0` | `cluster` | 8 | 4 | 0.25 | 0.666 | 0.714 | **`known_species`** | bank_rejected; min_independent_sources; source_concentration:0.62 |
| `1` | `cluster` | 5 | 5 | 1.00 | 0.200 | 0.200 | **`ambiguous_insufficient_evidence`** | no_artefact_explanation; stable_cluster; narrow_time_window:09:00-11:00 (0.80) |
| `2` | `cluster` | 7 | 4 | 0.14 | 0.779 | 0.880 | **`known_species`** | bank_rejected |
| `3` | `cluster` | 6 | 6 | 0.00 | 0.440 | 0.440 | **`known_species`** | bank_rejected; stable_cluster |
| `4` | `cluster` | 7 | 7 | 0.00 | 0.822 | 0.813 | **`known_species`** | bank_rejected |
| `5` | `cluster` | 13 | 9 | 0.00 | 0.925 | 0.962 | **`known_species`** | bank_rejected |
| `6` | `cluster` | 12 | 11 | 0.00 | 0.759 | 0.714 | **`known_species`** | bank_rejected |
| `7` | `cluster` | 42 | 12 | 0.64 | 0.784 | 0.811 | **`ambiguous_insufficient_evidence`** | bank_rejected |
| `8` | `cluster` | 5 | 4 | 1.00 | 0.438 | 0.872 | **`ambiguous_insufficient_evidence`** | stable_cluster |
| `9` | `cluster` | 26 | 18 | 0.04 | 0.713 | 0.756 | **`known_species`** | bank_rejected |
| `10` | `cluster` | 12 | 9 | 0.08 | 0.717 | 0.705 | **`known_species`** | bank_rejected |
| `11` | `cluster` | 35 | 19 | 0.26 | 0.910 | 0.952 | **`known_species`** | bank_rejected |
