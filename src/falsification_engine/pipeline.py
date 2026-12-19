"""Run ARANYA's end-to-end Central Falsification Engine and export structured outputs.

Reads frozen Person 1 & Person 2 outputs (plus Person 3 BioCLIP 2 when available).
Writes ONLY to `outputs/falsification/` (never modifies `outputs/audio/` or `outputs/images/`).

Outputs:
- outputs/falsification/evidence_records.json
- outputs/falsification/falsification_results.csv
- outputs/falsification/verdicts.csv
- outputs/falsification/investigation_queue.csv
- outputs/falsification/system_status.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .evidence_collector import collect_project_evidence
from .falsification_tests import run_all_falsification_tests
from .verdict_generator import build_investigation_queue, generate_verdict


def run_falsification_pipeline(
    project_root: Path | str = ".",
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    root = Path(project_root)
    out = Path(output_dir) if output_dir else root / "outputs" / "falsification"
    out.mkdir(parents=True, exist_ok=True)

    records, system_status = collect_project_evidence(root)
    verdicts = []
    test_rows = []

    for rec in records:
        tests = run_all_falsification_tests(rec)
        verdict = generate_verdict(rec, tests)
        verdicts.append(verdict)
        for t in tests:
            test_rows.append(
                {
                    "observation_id": rec.observation_id,
                    "modality": rec.modality,
                    "source_filename": rec.source_filename,
                    "test_name": t.test_name,
                    "status": t.status,
                    "explanation": t.explanation,
                    "evidence_examined": json.dumps(t.evidence_examined, ensure_ascii=False),
                    "data_limitations": "; ".join(t.data_limitations),
                }
            )

    queue = build_investigation_queue(verdicts)

    # 1. JSON bundle (full traceable evidence + verdict ledger)
    bundle = {
        "system_status": system_status,
        "records": [r.to_dict() for r in records],
        "verdicts": [v.to_dict() for v in verdicts],
    }
    (out / "evidence_records.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Falsification test results CSV (one row per observation × test)
    pd.DataFrame(test_rows).to_csv(out / "falsification_results.csv", index=False)

    # 3. Verdicts CSV
    verdict_rows = [
        {
            "observation_id": v.observation_id,
            "modality": v.modality,
            "source_filename": v.source_filename,
            "dataset_label": v.dataset_label,
            "primary_verdict": v.primary_verdict,
            "link_status": v.link_status,
            "linked_observation_ids": ";".join(v.linked_observation_ids),
            "tests_completed": ";".join(v.tests_completed),
            "tests_unavailable": ";".join(v.tests_unavailable),
            "supporting_evidence": " | ".join(v.supporting_evidence),
            "contradicting_evidence": " | ".join(v.contradicting_evidence),
            "missing_evidence": ";".join(v.missing_evidence),
            "explanation": v.explanation,
            "recommended_next_investigation": v.recommended_next_investigation,
        }
        for v in verdicts
    ]
    verdicts_df = pd.DataFrame(verdict_rows)
    verdicts_df.to_csv(out / "verdicts.csv", index=False)

    # 4. Prioritized investigation queue CSV
    queue_rows = [
        {
            **item.to_dict(),
            "missing_evidence": ";".join(item.missing_evidence),
        }
        for item in queue
    ]
    pd.DataFrame(queue_rows).to_csv(out / "investigation_queue.csv", index=False)

    # 5. System status JSON with real summary counts
    verdict_counts = verdicts_df["primary_verdict"].value_counts().to_dict() if len(verdicts_df) else {}
    by_mod_verdict = (
        verdicts_df.groupby(["modality", "primary_verdict"]).size().reset_index(name="count").to_dict(orient="records")
        if len(verdicts_df)
        else []
    )
    summary = {
        **system_status,
        "verdict_counts": verdict_counts,
        "verdicts_by_modality": by_mod_verdict,
        "investigation_queue_count": len(queue),
        "output_dir": out.as_posix(),
    }
    (out / "system_status.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return summary


def main() -> None:
    summary = run_falsification_pipeline()
    print("=== ARANYA Central Falsification Engine Run Complete ===")
    print(f"Total observations:  {summary['total_observations']} "
          f"(audio={summary['audio_observations']}, image={summary['image_observations']})")
    print(f"Cross-modal links:   {summary['cross_modal_links']} (independent datasets preserved)")
    print(f"Audio is_perch:      {summary['audio_embedding_is_perch']}")
    print(f"BioCLIP available:   {summary['bioclip_status'].get('available')}")
    print(f"Validation issues:   {summary['validation_issue_count']}")
    print(f"Verdict counts:      {summary['verdict_counts']}")
    print("By modality:")
    for row in summary["verdicts_by_modality"]:
        print(f"  {row['modality']:5s} | {row['primary_verdict']:32s} | {row['count']}")
    print(f"Outputs saved under: {summary['output_dir']}")


if __name__ == "__main__":
    main()
