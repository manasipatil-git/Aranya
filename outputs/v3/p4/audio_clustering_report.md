# ARANYA — Phase 4 Audio Clustering Report

- **Dataset:** `birdclef-2024_western_ghats`
- **Model:** `BirdNET-v2.4-fp16-litert-fallback` (`1024`-dim)
- **Synthetic excluded:** `0`
- **Primary algorithm:** `HDBSCAN` `{'min_cluster_size': 3, 'min_samples': 2, 'metric': 'cosine_precomputed'}`
- **Unseen stream (`n=100`):** `2` clusters, `7` noise (`noise_share=0.0700`)
- **Parameter sensitivity (mean ARI vs alternates):** `0.3004` (min `-0.0852`)
- **Resampling stability (`25` runs × `80%`):** mean noise consistency = `0.9128`
- **Cluster verdict counts:** `{'ambiguous_insufficient_evidence': 3}` (`candidate_biological_pattern=0`)

> **Zero label leakage:** Dataset labels were NOT used to form clusters, measure stability, run artefact checks, or assign verdicts. Purity and NMI below are computed **strictly post-hoc**.

## Post-Hoc Evaluation Metrics (Unseen Stream)

- **HDBSCAN:** purity (non-noise) = `0.129`, NMI (all) = `0.1824`, NMI (non-noise) = `0.0926`, noise share = `0.07`
- **Agglomerative comparator:** purity = `0.8667`, NMI (all) = `0.3713`, noise share = `0.7`

## Cluster-Level Evidence Summary

| Cluster | Kind | Size | Sources | Unk. Bank % | Persistence | Consistency | Verdict | Failed Gates / Flags |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `-1` | `isolated_outlier` | 7 | 7 | 0.00 | 0.000 | 0.000 | **`ambiguous_insufficient_evidence`** | bank_rejected; min_independent_sources; stable_cluster; sufficient_evidence |
| `0` | `cluster` | 89 | 76 | 0.67 | 0.557 | 0.479 | **`ambiguous_insufficient_evidence`** | bank_rejected; stable_cluster |
| `1` | `cluster` | 4 | 4 | 0.50 | 0.520 | 0.520 | **`ambiguous_insufficient_evidence`** | bank_rejected; stable_cluster |
