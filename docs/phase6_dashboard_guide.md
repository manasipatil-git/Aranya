# ARANYA Phase 6 — Evidence Dashboard Guide (Stage 4)

Run locally from the repository root:

```powershell
.\.venv\Scripts\streamlit.exe run src/dashboard/app.py
```

## Two Clearly Separated Views

1. **`10. Phase 6 — Unified Evidence (Primary)`** *(default first tab, read-only)*
   - Reads strictly from `outputs/v3/p6/stage2/` and `outputs/v3/p6/stage3/`.
   - Displays authoritative conservative verdicts (`audio`: `38` `known_species`, `60` `ambiguous_insufficient_evidence`, `2` `noise_or_artefact`; `image`: `0` `known_species`, `480` `ambiguous_insufficient_evidence`; `clusters`: `0` `candidate_biological_pattern`).
   - Shows the full downgrade audit trail (`216` rows), `possible_match` labels marked unconfirmed, all six ordered falsification checks per record, all seven candidate-promotion gates per cluster, prioritised investigation queue (`596` rows), and Stage 3 cross-modal linkage (`0` real cross-modal links).
   - Missing image-quality assessments (`475 / 480`) display explicitly as `not_available` (never `clean` or `good`).
   - Synthetic test fixtures never enter real-data dashboard counts.

2. **`Legacy Baseline View (Sections 1–9)`**
   - Explicitly marked: `Legacy baseline — dataset-label-dependent; not the current scientific verdict.`
   - Kept separate from Phase 6 verdict counts for backward transparency.

## Protected Refresh Safeguard

The sidebar **Reload Cached Outputs (Read-Only)** button clears Streamlit caches only. It **never** calls `run_falsification_pipeline()` or overwrites `outputs/falsification/` or any Phase 1–6 outputs.

## Mandatory Data Limitations

- BirdCLEF 2024 audio (Western Ghats, India) and CCT20 images (US California/Southwest) are **independent datasets** with zero cross-modal corroboration.
- BirdCLEF lacks verified capture timestamps matching CCT20 event windows.
- CCT20 and BirdCLEF share zero verified physical observation station identifiers.
- Image `matched_known_bank` matches are unconfirmed (`reference_match_unconfirmed`), not definitive species identifications.
- Missing image quality remains `not_available`, never assumed clean.
