# ARANYA Phase 5 — Provenance, Environment & Reproducibility

- **Generated (UTC):** `2026-12-23T20:10:21Z`
- **Python:** `3.13.4` on `Windows 11`
- **Available RAM during run:** `1.3 GB` (BioCLIP 2 degraded re-inference gated at `>= 4.0 GB`)
- **Random seed:** `42`
- **Adaption AI API calls / credits spent:** `0` (`0` credits)
- **Protected outputs modified?** None (`outputs/audio/`, `outputs/images/`, `outputs/falsification/`, `outputs/adaption/`, `outputs/v2/`, `outputs/v3/p4/`, `data/`, `backups/` untouched).

## Datasets & Licences

| Stream | Source | Count Used | Fauna Region | Licence |
| --- | --- | ---: | --- | --- |
| Audio (real quality + degradation base) | BirdCLEF 2024 (`data/v2/audio_manifest.csv`) | 300 `.ogg` (15 used for degradation) | Western Ghats, India | CC BY-NC-SA 4.0 / CC BY-SA 4.0 (per `audio_manifest.csv`) |
| Environmental noise (standalone) | **None available locally** | 0 | N/A | Stop condition documented in `environmental_noise_evaluation.md` |
| Image (local pixel quality + degradation) | CCT20 local sample (`data/images/raw/`, `crops/`) | 25 raw + 20 crops | US California/Southwest (**NOT Western Ghats**) | CDLA-Permissive-1.0 (CCT20 / LILA Science) |
| Image (1,440 end-to-end metrics) | Phase 2.1 Colab verified outputs (`outputs/v2/`) | 1,440 manifest rows (`1,187` ok + `253` miss) | US California/Southwest (**NOT Western Ghats**) | CDLA-Permissive-1.0 |
| Synthetic degradations | Generated in-memory / `TemporaryDirectory` by `src/quality_v3/degradation.py` | 90 audio + 240 image variants | Synthetic (`is_synthetic=True`) | Never persisted into real datasets/banks |

## Exact Reproducible Command

```powershell
.\.venv\Scripts\python.exe scripts/run_phase5_quality.py
```
