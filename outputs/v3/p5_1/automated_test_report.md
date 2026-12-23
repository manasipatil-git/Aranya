# ARANYA Phase 5.1 — Automated Test Report

- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** **60 passed in 9.19s** (0 failed, 0 errors, 0 skipped)
- **Existing regression tests:** 54/54 passed unchanged.
- **New Phase 5.1 tests (`tests/test_phase5_1_quality.py`):** 6/6 passed:
  1. `test_quiet_bird_recording_is_not_corrupted` — PASS
  2. `test_sparse_bird_calls_are_not_corrupted` — PASS
  3. `test_long_natural_silence_with_one_real_call_is_preserved` — PASS
  4. `test_genuine_empty_digital_silence_and_flat_hiss_are_corrupt` — PASS
  5. `test_too_short_and_severely_clipped_recordings_flagged` — PASS (caught and fixed clipping precedence over `flat_noise_no_events` in `src/quality_v3/audio_activity.py`)
  6. `test_saved_phase5_1_outputs_and_honest_bioclip2_blocker` — PASS
