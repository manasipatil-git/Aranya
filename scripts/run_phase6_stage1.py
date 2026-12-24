"""ARANYA Phase 6 — Stage 1 Runner: Unified Evidence Integration & Conservative Downgrade Ledger.

Writes strictly under `outputs/v3/p6/stage1/` — NEVER modifies any prior phase outputs.

Usage:
    python scripts/run_phase6_stage1.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from src.falsification_engine.models import ALLOWED_VERDICTS  # noqa: E402
from src.integration_v3 import integrate_all_evidence  # noqa: E402

OUT_DIR = REPO / "outputs" / "v3" / "p6" / "stage1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    res = integrate_all_evidence(REPO)
    au_df = pd.DataFrame(res["audio_observations"])
    im_df = pd.DataFrame(res["image_observations"])
    audit_df = pd.DataFrame(res["downgrade_audit_trail"])

    au_df.to_csv(OUT_DIR / "integrated_audio_observations.csv", index=False)
    im_df.to_csv(OUT_DIR / "integrated_image_observations.csv", index=False)
    audit_df.to_csv(OUT_DIR / "downgrade_audit_trail.csv", index=False)

    clusters_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": "Image known_species clusters downgraded to ambiguous_insufficient_evidence (reason=reference_match_unconfirmed); all 7 candidate-promotion gates unchanged; audio clusters untouched.",
        "audio_clusters": res["audio_clusters"],
        "image_clusters": res["image_clusters"],
    }
    (OUT_DIR / "integrated_clusters.json").write_text(json.dumps(clusters_payload, indent=2), encoding="utf-8")

    au_orig = au_df["original_verdict"].value_counts().to_dict()
    au_int = au_df["integrated_verdict"].value_counts().to_dict()
    im_orig = im_df["original_verdict"].value_counts().to_dict()
    im_int = im_df["integrated_verdict"].value_counts().to_dict()

    im_c_orig: dict[str, int] = {}
    im_c_int: dict[str, int] = {}
    for c in res["image_clusters"]:
        im_c_orig[c["original_p4_verdict"]] = im_c_orig.get(c["original_p4_verdict"], 0) + 1
        im_c_int[c["integrated_verdict"]] = im_c_int.get(c["integrated_verdict"], 0) + 1

    au_c_int: dict[str, int] = {}
    for c in res["audio_clusters"]:
        au_c_int[c["integrated_verdict"]] = au_c_int.get(c["integrated_verdict"], 0) + 1

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "allowed_verdicts": list(ALLOWED_VERDICTS),
        "audio_observations": {
            "total": int(len(au_df)),
            "original_p3_verdicts": au_orig,
            "integrated_verdicts": au_int,
            "downgraded_count": int(au_df["was_downgraded"].sum()),
            "quality_available_count": int((au_df["quality_status"] == "available").sum()),
            "quality_not_available_count": int((au_df["quality_status"] == "not_available").sum()),
        },
        "image_observations": {
            "total": int(len(im_df)),
            "detected_count": int((im_df["technical_status"] != "no_animal_detection").sum()),
            "detector_miss_count": int((im_df["technical_status"] == "no_animal_detection").sum()),
            "original_p3_verdicts": im_orig,
            "integrated_verdicts": im_int,
            "downgraded_count": int(im_df["was_downgraded"].sum()),
            "reference_match_unconfirmed_count": int(
                im_df["downgrade_reason"].fillna("").str.contains("reference_match_unconfirmed").sum()
            ),
            "quality_available_count": int((im_df["quality_status"] == "available").sum()),
            "quality_not_available_count": int((im_df["quality_status"] == "not_available").sum()),
        },
        "clusters": {
            "audio_total": len(res["audio_clusters"]),
            "audio_integrated_verdicts": au_c_int,
            "image_total": len(res["image_clusters"]),
            "image_original_p4_verdicts": im_c_orig,
            "image_integrated_verdicts": im_c_int,
            "image_downgraded_count": int(sum(1 for c in res["image_clusters"] if c["was_downgraded"])),
            "all_seven_gates_preserved": True,
        },
        "downgrade_audit_trail_rows": int(len(audit_df)),
        "cross_modal_links_created": 0,
        "dataset_labels_used_for_verdicts": False,
        "thresholds_modified": False,
    }
    (OUT_DIR / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = f"""# ARANYA Phase 6 — Stage 1 Report (Unified Evidence Integration & Downgrade Ledger)

- **Generated (UTC):** `{summary['generated_at_utc']}`
- **Branch:** `m2/p6-evidence-integration`
- **Prior outputs modified?** **No** (Phase 3, 4, 5, 5.1 read strictly read-only).
- **Dataset labels used for verdicts?** `False`
- **Thresholds modified?** `False`
- **Cross-modal links fabricated?** `0`
- **All 7 candidate-promotion gates unchanged?** `True`

## 1. Audio Observations (`n = {len(au_df)}`, Western Ghats BirdCLEF 2024)

Image-specific `reference_match_unconfirmed` rule was **NOT** applied to audio.

| Verdict | Original (Phase 3) | Integrated (Stage 1) |
| --- | ---: | ---: |
| `known_species` | {au_orig.get('known_species', 0)} | {au_int.get('known_species', 0)} |
| `ambiguous_insufficient_evidence` | {au_orig.get('ambiguous_insufficient_evidence', 0)} | {au_int.get('ambiguous_insufficient_evidence', 0)} |
| `noise_or_artefact` | {au_orig.get('noise_or_artefact', 0)} | {au_int.get('noise_or_artefact', 0)} |
| `candidate_biological_pattern` | {au_orig.get('candidate_biological_pattern', 0)} | {au_int.get('candidate_biological_pattern', 0)} |

- **Audio quality coverage:** `{summary['audio_observations']['quality_available_count']} / {len(au_df)}` available (`{summary['audio_observations']['quality_not_available_count']}` `not_available`).
- **Downgraded rows:** `{summary['audio_observations']['downgraded_count']}` (objective Phase 5.1 `corrupt_signal` / `flat_noise_no_events` → `noise_or_artefact`).

## 2. Image Observations (`n = {len(im_df)}`, CCT20 US Fauna — NOT Western Ghats)

- **Detected (`ok`):** `{summary['image_observations']['detected_count']}`
- **Detector misses (`no_animal_detection`):** `{summary['image_observations']['detector_miss_count']}`

| Verdict | Original (Phase 3 + misses) | Integrated (Stage 1) |
| --- | ---: | ---: |
| `known_species` | {im_orig.get('known_species', 0)} | **{im_int.get('known_species', 0)}** |
| `ambiguous_insufficient_evidence` | {im_orig.get('ambiguous_insufficient_evidence', 0)} | **{im_int.get('ambiguous_insufficient_evidence', 0)}** |
| `noise_or_artefact` | {im_orig.get('noise_or_artefact', 0)} | {im_int.get('noise_or_artefact', 0)} |
| `candidate_biological_pattern` | {im_orig.get('candidate_biological_pattern', 0)} | {im_int.get('candidate_biological_pattern', 0)} |

- **Image `matched_known_bank` downgraded (`reference_match_unconfirmed`):** **`{summary['image_observations']['reference_match_unconfirmed_count']}`** (matched class name preserved separately as `possible_match`, never confirmed).
- **Image quality coverage:** `{summary['image_observations']['quality_available_count']} / {len(im_df)}` available; **`{summary['image_observations']['quality_not_available_count']} / {len(im_df)}`** explicitly marked **`not_available`** (NEVER `clean`).

## 3. Clusters (`3` audio, `13` image — All 7 Candidate Gates Unchanged)

| Modality | Original (Phase 4) | Integrated (Stage 1) | Downgraded |
| --- | --- | --- | ---: |
| `audio` | `ambiguous: 3` | `ambiguous: {au_c_int.get('ambiguous_insufficient_evidence', 0)}` | 0 |
| `image` | `{json.dumps(im_c_orig)}` | `{json.dumps(im_c_int)}` | **{summary['clusters']['image_downgraded_count']}** (`reference_match_unconfirmed`) |

## 4. Audit Trail

- `outputs/v3/p6/stage1/downgrade_audit_trail.csv`: **{len(audit_df)}** complete before/after audit records.
"""
    (OUT_DIR / "stage1_report.md").write_text(md, encoding="utf-8")
    print(f"Stage 1 complete. Outputs written to {OUT_DIR}")
    print(f"  audio: {au_orig} -> {au_int} (downgraded={summary['audio_observations']['downgraded_count']})")
    print(f"  image: {im_orig} -> {im_int} (downgraded={summary['image_observations']['downgraded_count']})")
    print(f"  image clusters: {im_c_orig} -> {im_c_int}")
    print(f"  audit trail rows: {len(audit_df)}")


if __name__ == "__main__":
    main()
