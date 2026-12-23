"""Track A (read-only Invent check) + Track B (Adapt <= 1 credit on 34-row real seed).

Hard cap: 121.0 total credits (120.0 already reserved for Invent + <= 1.0 for Adapt).
NEVER launches a second Invent job.
NEVER launches AutoScientist, Augment, Expand, or Extend Trajectories.
NEVER modifies Person 1, Person 2, Person 3, or Falsification Engine outputs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import scripts.adaption_run_approved as helpers  # noqa: E402

INVENT_ID = "805433fb-816e-4aea-b25c-998e735b7da2"
REAL_SEED_ID = "fb2b2ccc-926f-4239-a1a9-61b1cea75881"
OUT_DIR = PROJECT_ROOT / "outputs" / "adaption"
DATA_DIR = PROJECT_ROOT / "data" / "adaption"


def main() -> None:
    if not helpers._load_dotenv_key_silently():
        raise RuntimeError("ADAPTION_API_KEY not found in environment or .env")

    from adaption import Adaption
    from adaption.resources import datasets as ds_res

    client = Adaption()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ===== TRACK A: Single read-only Invent inspection + resume/retry options =====
    inv_status = helpers._to_jsonable(client.datasets.get_status(INVENT_ID))
    inv_detail = helpers._to_jsonable(client.datasets.get(INVENT_ID))
    resume_retry_methods = [
        m for m in dir(ds_res.DatasetsResource)
        if any(k in m.lower() for k in ("resume", "retry", "cancel", "restart", "delete"))
    ]
    print(f"[Track A] Invent {INVENT_ID} status={inv_status.get('status')} rows={inv_status.get('row_count')} progress={inv_status.get('progress')}", flush=True)
    print(f"[Track A] SDK dataset lifecycle methods (resume/retry/cancel/delete): {resume_retry_methods}", flush=True)

    inv_rep_path = OUT_DIR / "invent_execution_report.json"
    inv_rep = json.loads(inv_rep_path.read_text(encoding="utf-8")) if inv_rep_path.exists() else {}
    inv_rep.update({
        "last_checked_utc": datetime.now(timezone.utc).isoformat(),
        "status": str(inv_status.get("status") or inv_rep.get("status")),
        "server_row_count": inv_status.get("row_count"),
        "server_progress": inv_status.get("progress"),
        "server_error_data": inv_status.get("error_data"),
        "server_updated_at": inv_detail.get("updated_at") if isinstance(inv_detail, dict) else None,
        "sdk_resume_retry_options": resume_retry_methods,
        "note_track_a": (
            "No resume/retry/cancel method exists on DatasetsResource in adaption 0.21.0 (only delete). "
            "Preserved job ID without relaunching."
        ),
    })
    helpers._save_json(inv_rep_path, inv_rep)

    # If Invent happened to complete since last check, download it cleanly!
    if str(inv_status.get("status") or "").lower() in {"completed", "succeeded", "ready", "success"}:
        blueprint = json.loads((DATA_DIR / "synthetic_challenge_blueprint.json").read_text(encoding="utf-8"))
        raw_p = DATA_DIR / "aranya_synthetic_invent_1200_raw.jsonl"
        tag_p = DATA_DIR / "aranya_synthetic_invent_1200_tagged.jsonl"
        nb = helpers._download_dataset_jsonl(client, INVENT_ID, raw_p)
        val = helpers._validate_and_tag_synthetic(raw_p, tag_p, blueprint)
        helpers._save_json(OUT_DIR / "synthetic_dataset_validation.json", val)
        inv_rep["downloaded_bytes"] = nb
        inv_rep["downloaded_file"] = raw_p.as_posix()
        inv_rep["validation_summary"] = {
            "passed_hard_gates": val["passed_hard_gates"],
            "parsed_row_count": val["parsed_row_count"],
        }
        helpers._save_json(inv_rep_path, inv_rep)
        print(f"[Track A] BONUS! Invent completed and downloaded {nb:,} bytes ({val['parsed_row_count']} rows)!", flush=True)

    # ===== TRACK B: Adapt on 34-row real train seed (STRICT <= 1.0 credit gate) =====
    adapt_rep: dict = {
        "experiment": "adapt_real_train_seed_34",
        "dataset_id": REAL_SEED_ID,
        "approved_remaining_credit_cap": 1.0,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "not_started",
        "run_id": None,
        "estimated_credits": None,
        "available_credits_before": None,
        "available_credits_after": None,
        "actual_credits_spent": None,
        "error": None,
    }
    eval_rep: dict = {"dataset_id": REAL_SEED_ID, "status": "not_fetched"}

    try:
        # Check live balance before Adapt (0 credits)
        try:
            bp_before = helpers._to_jsonable(
                client.datasets.invent(
                    name="aranya_bp_before_adapt",
                    training_type="instruction_dataset",
                    rows=10,
                    dataset_prompt="Balance check only.",
                    estimate=True,
                )
            )
            adapt_rep["available_credits_before"] = bp_before.get("available_credits")
            print(f"[Track B] Live balance before Adapt: {adapt_rep['available_credits_before']}", flush=True)
        except Exception as exc:
            adapt_rep["balance_before_note"] = f"{type(exc).__name__}: {exc}"

        # Fresh estimate=True for Adapt
        est = helpers._to_jsonable(
            client.datasets.adapt(
                REAL_SEED_ID,
                column_mapping={"prompt": "prompt", "completion": "completion"},
                training_type="instruction_dataset",
                estimate=True,
            )
        )
        adapt_rep["fresh_estimate_response"] = est
        est_c = float(est.get("estimated_credits_consumed") or est.get("estimatedCreditsConsumed") or 0.0)
        adapt_rep["estimated_credits"] = est_c
        print(f"[Track B] Fresh Adapt estimate: {est_c} credits (est. {est.get('estimated_minutes')} min)", flush=True)

        if est_c > 1.0:
            adapt_rep["status"] = "blocked_over_1_credit_cap"
            adapt_rep["error"] = f"Adapt estimate {est_c} exceeds remaining approved 1.0 credit cap."
            helpers._save_json(OUT_DIR / "adapt_execution_report.json", adapt_rep)
            print(f"[Track B] STOPPED: {adapt_rep['error']}", flush=True)
            return

        # Launch Adapt independently (<= 1.0 credit verified!)
        print("[Track B] Launching Adapt on 34-row real train seed...", flush=True)
        launch = helpers._to_jsonable(
            client.datasets.adapt(
                REAL_SEED_ID,
                column_mapping={"prompt": "prompt", "completion": "completion"},
                job_specification={"idempotency_key": "aranya-adapt-real34-recovery-v1"},
                training_type="instruction_dataset",
                estimate=False,
            )
        )
        adapt_rep["launch_response"] = launch
        adapt_rep["run_id"] = launch.get("run_id") or launch.get("runId") or launch.get("id")
        adapt_rep["status"] = str(launch.get("status") or "launched")
        helpers._save_json(OUT_DIR / "adapt_execution_report.json", adapt_rep)
        print(f"[Track B] Launched! run_id={adapt_rep['run_id']}", flush=True)

        final_st = helpers._to_jsonable(client.datasets.wait_for_completion(REAL_SEED_ID, timeout=1800.0))
        adapt_rep["final_status_response"] = final_st
        st_str = str(final_st.get("status") or "").lower()
        adapt_rep["status"] = st_str
        print(f"[Track B] Final status: {st_str}", flush=True)

        if st_str in {"completed", "succeeded", "ready", "success"}:
            adapted_path = DATA_DIR / "aranya_real_train_adapted_34.jsonl"
            nb_ad = helpers._download_dataset_jsonl(client, REAL_SEED_ID, adapted_path)
            adapt_rep["downloaded_bytes"] = nb_ad
            adapt_rep["downloaded_file"] = adapted_path.as_posix()
            lines_ad = [l for l in adapted_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            adapt_rep["downloaded_row_count"] = len(lines_ad)
            print(f"[Track B] Downloaded {nb_ad:,} bytes ({len(lines_ad)} rows) to {adapted_path.as_posix()}", flush=True)

            # Fetch before/after evaluation
            try:
                ev = helpers._to_jsonable(client.datasets.wait_for_evaluation(REAL_SEED_ID, timeout=600.0))
                eval_rep = ev if isinstance(ev, dict) else {"raw": ev}
            except Exception as exc:
                try:
                    ev = helpers._to_jsonable(client.datasets.get_evaluation(REAL_SEED_ID))
                    eval_rep = ev if isinstance(ev, dict) else {"raw": ev}
                except Exception as exc2:
                    eval_rep = {"error": f"wait={exc} | get={exc2}"}
            helpers._save_json(OUT_DIR / "adapt_evaluation.json", eval_rep)
            print(f"[Track B] Evaluation saved: status={eval_rep.get('status')}", flush=True)
        else:
            helpers._save_json(OUT_DIR / "adapt_evaluation.json", eval_rep)

        # Balance after Adapt
        try:
            bp_after = helpers._to_jsonable(
                client.datasets.invent(
                    name="aranya_bp_after_adapt",
                    training_type="instruction_dataset",
                    rows=10,
                    dataset_prompt="Balance check only.",
                    estimate=True,
                )
            )
            adapt_rep["available_credits_after"] = bp_after.get("available_credits")
            if adapt_rep["available_credits_before"] is not None and adapt_rep["available_credits_after"] is not None:
                adapt_rep["actual_credits_spent"] = round(
                    float(adapt_rep["available_credits_before"]) - float(adapt_rep["available_credits_after"]), 2
                )
            print(f"[Track B] Live balance after Adapt: {adapt_rep['available_credits_after']} (spent={adapt_rep['actual_credits_spent']})", flush=True)
        except Exception as exc:
            adapt_rep["balance_after_note"] = f"{type(exc).__name__}: {exc}"

        adapt_rep["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        helpers._save_json(OUT_DIR / "adapt_execution_report.json", adapt_rep)

    except Exception as exc:
        adapt_rep["error"] = f"{type(exc).__name__}: {exc}"
        helpers._save_json(OUT_DIR / "adapt_execution_report.json", adapt_rep)
        helpers._save_json(OUT_DIR / "adapt_evaluation.json", eval_rep)
        print(f"[Track B] ERROR: {adapt_rep['error']}", flush=True)
        raise


if __name__ == "__main__":
    main()
