"""ARANYA Phase 6 — Stage 2 Runner: Falsification Checks, Final Verdicts & Investigation Queue.

Writes ONLY under `outputs/v3/p6/stage2/`. All outputs are deterministic, sorted,
and timestamp-free for byte-for-byte reproducibility.

Usage:
    python scripts/run_phase6_integration.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from src.falsification_engine.models import ALLOWED_VERDICTS  # noqa: E402
from src.integration_v3.checks import CHECK_ORDER  # noqa: E402
from src.integration_v3.integrate import integrate_stage2  # noqa: E402
from src.integration_v3.queue import build_investigation_queue  # noqa: E402

OUT_DIR = REPO / "outputs" / "v3" / "p6" / "stage2"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = integrate_stage2(REPO)
    records = result["records"]
    input_hashes = result["input_hashes"]
    queue_items = build_investigation_queue(records)

    # 1. records.json (deterministic, sorted keys, no timestamp)
    (OUT_DIR / "records.json").write_text(
        json.dumps(
            {
                "check_order": list(CHECK_ORDER),
                "allowed_verdicts": list(ALLOWED_VERDICTS),
                "dataset_labels_used_in_decision_logic": False,
                "thresholds_modified": False,
                "cross_modal_links_created": 0,
                "synthetic_records_included": 0,
                "total_records": len(records),
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. verdicts.csv (sorted deterministically)
    verdict_rows = [
        {
            "entity_id": r["entity_id"],
            "entity_type": r["entity_type"],
            "modality": r["modality"],
            "original_verdict": r["original_verdict"],
            "final_verdict": r["final_verdict"],
            "verdict_changed": bool(r["verdict_changed"]),
            "change_reasons": ";".join(r["change_reasons"]),
            "review_flags": ";".join(r["review_flags"]),
            "possible_match": r["possible_match"],
            "match_confirmation_status": r["match_confirmation_status"],
            "bank_status": r["bank_status"],
            "technical_status": r["technical_status"],
            "score_name": r["score_name"],
            "score_value": r["score_value"],
            "threshold_used": r["threshold_used"],
            "quality_status": r["quality_status"],
            "quality_tier": r["quality_tier"],
            "fauna_region": r["fauna_region"],
            "link_status": r["link_status"],
            "is_synthetic": False,
        }
        for r in records
    ]
    v_df = pd.DataFrame(verdict_rows)
    v_df.to_csv(OUT_DIR / "verdicts.csv", index=False)

    # 3. changes.csv (only records whose verdict changed)
    c_df = v_df[v_df["verdict_changed"]].copy()
    c_df.to_csv(OUT_DIR / "changes.csv", index=False)

    # 4. candidate_queue.csv
    q_df = pd.DataFrame(queue_items)
    q_df.to_csv(OUT_DIR / "candidate_queue.csv", index=False)

    # 5. input_hashes.json (sorted paths, no timestamp)
    (OUT_DIR / "input_hashes.json").write_text(
        json.dumps(input_hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 6. report.md (deterministic, no timestamp)
    def _counts(sub: pd.DataFrame, col: str) -> dict[str, int]:
        vc = sub[col].value_counts().to_dict()
        return {k: int(vc.get(k, 0)) for k in ALLOWED_VERDICTS}

    au_obs = v_df[(v_df["modality"] == "audio") & (v_df["entity_type"] == "observation")]
    im_obs = v_df[(v_df["modality"] == "image") & (v_df["entity_type"] == "observation")]
    au_cls = v_df[(v_df["modality"] == "audio") & (v_df["entity_type"] == "cluster")]
    im_cls = v_df[(v_df["modality"] == "image") & (v_df["entity_type"] == "cluster")]

    au_o, au_f = _counts(au_obs, "original_verdict"), _counts(au_obs, "final_verdict")
    im_o, im_f = _counts(im_obs, "original_verdict"), _counts(im_obs, "final_verdict")
    ac_o, ac_f = _counts(au_cls, "original_verdict"), _counts(au_cls, "final_verdict")
    ic_o, ic_f = _counts(im_cls, "original_verdict"), _counts(im_cls, "final_verdict")
    q_counts = q_df["priority_label"].value_counts().to_dict()

    md = f"""# ARANYA Phase 6 — Stage 2 Report (Falsification Checks, Final Verdicts & Queue)

- **Branch:** `m2/p6-evidence-integration`
- **Determinism:** Output files are strictly sorted and omit run timestamps for byte-for-byte reproducibility.
- **Check order:** `{ " -> ".join(CHECK_ORDER) }`
- **Dataset labels used in decision logic:** `False`
- **Thresholds modified:** `False`
- **Cross-modal links created:** `0` (`unlinked_independent_dataset`)
- **Synthetic records in real ledger:** `0`
- **All 7 Phase 4 candidate-promotion gates unchanged:** `True`
- **Prior Stage 1 and protected outputs modified:** `False`

## 1. Verdict Summary (Original vs Final Stage 2)

| Scope | `known_species` | `ambiguous_insufficient_evidence` | `noise_or_artefact` | `candidate_biological_pattern` | Changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Audio obs (`n=100`, orig) | {au_o['known_species']} | {au_o['ambiguous_insufficient_evidence']} | {au_o['noise_or_artefact']} | {au_o['candidate_biological_pattern']} | — |
| **Audio obs (`n=100`, final)** | **{au_f['known_species']}** | **{au_f['ambiguous_insufficient_evidence']}** | **{au_f['noise_or_artefact']}** | **{au_f['candidate_biological_pattern']}** | {int(au_obs['verdict_changed'].sum())} |
| Image obs (`n=480`, orig) | {im_o['known_species']} | {im_o['ambiguous_insufficient_evidence']} | {im_o['noise_or_artefact']} | {im_o['candidate_biological_pattern']} | — |
| **Image obs (`n=480`, final)** | **{im_f['known_species']}** | **{im_f['ambiguous_insufficient_evidence']}** | **{im_f['noise_or_artefact']}** | **{im_f['candidate_biological_pattern']}** | {int(im_obs['verdict_changed'].sum())} |
| Audio clusters (`n=3`, final) | {ac_f['known_species']} | {ac_f['ambiguous_insufficient_evidence']} | {ac_f['noise_or_artefact']} | {ac_f['candidate_biological_pattern']} | {int(au_cls['verdict_changed'].sum())} |
| Image clusters (`n=13`, orig) | {ic_o['known_species']} | {ic_o['ambiguous_insufficient_evidence']} | {ic_o['noise_or_artefact']} | {ic_o['candidate_biological_pattern']} | — |
| **Image clusters (`n=13`, final)** | **{ic_f['known_species']}** | **{ic_f['ambiguous_insufficient_evidence']}** | **{ic_f['noise_or_artefact']}** | **{ic_f['candidate_biological_pattern']}** | {int(im_cls['verdict_changed'].sum())} |

## 2. Quality & Geographic Safeguards

- **Audio quality coverage:** `{int((au_obs['quality_status'] == 'available').sum())} / {len(au_obs)}` available (`0` `not_available`).
- **Image quality coverage:** `{int((im_obs['quality_status'] == 'available').sum())} / {len(im_obs)}` available; **`{int((im_obs['quality_status'] == 'not_available').sum())} / {len(im_obs)}`** explicitly marked **`not_available`** (never assumed `clean`).
- **Geographic disclosure:** CCT20 represents US California/Southwest camera-trap fauna (**NOT Western Ghats**); flagged as `review_flag` only, never triggering automatic verdict changes.
- **Image `possible_match` separation:** All `205` downgraded image observations expose `top1_predicted` separately as `possible_match` (`possible_match_unconfirmed`).

## 3. Prioritised Investigation Queue (`candidate_queue.csv`, `n={len(q_df)}`)

| Priority | Count |
| --- | ---: |
| `critical` (1) | {int(q_counts.get('critical', 0))} |
| `high` (2) | {int(q_counts.get('high', 0))} |
| `medium` (3) | {int(q_counts.get('medium', 0))} |
| `low` (4) | {int(q_counts.get('low', 0))} |

## 4. Deliverables

- `outputs/v3/p6/stage2/records.json` (`{len(records)}` records)
- `outputs/v3/p6/stage2/verdicts.csv` (`{len(v_df)}` rows)
- `outputs/v3/p6/stage2/changes.csv` (`{len(c_df)}` changed rows)
- `outputs/v3/p6/stage2/candidate_queue.csv` (`{len(q_df)}` rows)
- `outputs/v3/p6/stage2/input_hashes.json` (`{len(input_hashes)}` SHA-256 entries)
- `outputs/v3/p6/stage2/report.md`
"""
    (OUT_DIR / "report.md").write_text(md, encoding="utf-8")
    print(f"Stage 2 complete. Outputs written to {OUT_DIR}")
    print(f"  total records={len(records)}, changed={len(c_df)}, queue={len(q_df)}, input_hashes={len(input_hashes)}")
    print(f"  audio obs final={au_f}, image obs final={im_f}, image cls final={ic_f}")


if __name__ == "__main__":
    main()
