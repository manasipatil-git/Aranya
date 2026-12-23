# ARANYA Phase 5 — Automated Test Report

- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** **54 passed in 10.84s** (0 failed, 0 errors, 0 skipped)
- **Existing regression tests:** 47/47 passed unchanged.
- **New Phase 5 tests (`tests/test_phase5_quality.py`):** 7/7 passed:
  1. `test_noise_only_and_severe_clipping_audio_can_be_noise_or_artefact` — PASS
  2. `test_poor_quality_audio_is_ambiguous_not_automatically_noise` — PASS
  3. `test_blurred_and_low_res_images_trigger_quality_warnings` — PASS
  4. `test_obstructed_animal_is_ambiguous_not_noise` — PASS
  5. `test_synthetic_and_poor_quality_blocked_from_banks_and_calibration` — PASS
  6. `test_quality_flags_never_fabricate_species_predictions` — PASS
  7. `test_saved_phase5_outputs_integrity_and_isolation` — PASS
