# ARANYA Phase 5.1 — Automated Test Report

- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** **61 passed in 12.00s** (0 failed, 0 errors, 0 skipped)
- **Existing regression tests:** 60/60 passed unchanged.
- **New Phase 5.1 integration test (`tests/test_phase5_1_quality.py`):** 7/7 passed:
  1. `test_quiet_bird_recording_is_not_corrupted` — PASS
  2. `test_sparse_bird_calls_are_not_corrupted` — PASS
  3. `test_long_natural_silence_with_one_real_call_is_preserved` — PASS
  4. `test_genuine_empty_digital_silence_and_flat_hiss_are_corrupt` — PASS
  5. `test_too_short_and_severely_clipped_recordings_flagged` — PASS
  6. `test_saved_phase5_1_outputs_and_honest_bioclip2_blocker` — PASS
  7. `test_integrated_colab_bioclip2_degradation_deliverables` — PASS (3/3 SHA-256 OK, Tesla T4, pinned revision `2957b322090f9cb17ae72c71981c7218a28d81e0`, 480 manifest = 394 detected + 86 misses, 0 bank overlap, `is_synthetic` isolation, frozen thresholds `0.85655` / `0.921625`)
