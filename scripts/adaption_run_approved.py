"""Execute ONLY the two user-approved Adaption experiments within a strict 121-credit cap.

Approved experiments:
  1. Invent: 1,200 synthetic biodiversity investigation examples (est. 120 credits).
  2. Adapt:  Improve uploaded 34-row real train seed
             dataset_id = fb2b2ccc-926f-4239-a1a9-61b1cea75881 (est. 1 credit).

Hard safety guardrails:
- Hard cap: TOTAL_APPROVED_CREDITS = 121.0
- Fresh `estimate=True` check before EACH paid launch.
- Stops immediately on 429 rate limit (reports retry-after seconds), auth failure,
  budget overrun, invalid Invent output, or missing provenance.
- NEVER launches AutoScientist, Expand, Augment, or Extend Trajectories.
- NEVER prints secrets or API keys.
- NEVER modifies Person 1, Person 2, Person 3, or Falsification Engine outputs.
- NEVER inserts synthetic records into real observation evidence ledgers.

Outputs:
- data/adaption/aranya_synthetic_invent_1200_raw.jsonl
- data/adaption/aranya_synthetic_invent_1200_tagged.jsonl
- data/adaption/aranya_real_train_adapted_34.jsonl
- outputs/adaption/invent_execution_report.json
- outputs/adaption/synthetic_dataset_validation.json
- outputs/adaption/adapt_execution_report.json
- outputs/adaption/adapt_evaluation.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "adaption"
OUT_DIR = PROJECT_ROOT / "outputs" / "adaption"
BLUEPRINT_PATH = DATA_DIR / "synthetic_challenge_blueprint.json"
BENCHMARK_PATH = DATA_DIR / "aranya_benchmark_heldout.jsonl"

REAL_SEED_DATASET_ID = "fb2b2ccc-926f-4239-a1a9-61b1cea75881"
INVENT_DATASET_NAME = "aranya_synthetic_challenge_1200"
INVENT_TARGET_ROWS = 1200
TOTAL_APPROVED_CREDITS = 121.0

ALLOWED_VERDICTS = {
    "known_species",
    "noise_or_artefact",
    "candidate_biological_pattern",
    "ambiguous_insufficient_evidence",
}


def _load_dotenv_key_silently() -> bool:
    if os.environ.get("ADAPTION_API_KEY"):
        return True
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return False
    lines = [
        l.strip()
        for l in env_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
        if l.strip() and not l.strip().startswith("#")
    ]
    for s in lines:
        if "=" in s:
            k, v = s.split("=", 1)
            if k.strip() == "ADAPTION_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    os.environ["ADAPTION_API_KEY"] = val
                    return True
    if len(lines) == 1 and "=" not in lines[0] and " " not in lines[0] and len(lines[0]) >= 20:
        os.environ["ADAPTION_API_KEY"] = lines[0].strip('"').strip("'")
        return True
    return False


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if hasattr(obj, "model_dump"):
        try:
            return _to_jsonable(obj.model_dump())
        except Exception:
            pass
    if hasattr(obj, "to_dict"):
        try:
            return _to_jsonable(obj.to_dict())
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        return {k: _to_jsonable(v) for k, v in obj.__dict__.items() if not k.startswith("_")}
    return str(obj)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _extract_retry_seconds(exc: Exception) -> int | None:
    m = re.search(r"Retry after\s+(\d+)\s*seconds", str(exc), re.I)
    return int(m.group(1)) if m else None


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _download_dataset_jsonl(client: Any, dataset_id: str, dest: Path) -> int:
    """Download a completed Adaption dataset as JSONL using SDK download()."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = client.datasets.download(dataset_id, file_format="jsonl")
    # Handle BinaryAPIResponse, bytes, str, or object with .content / .read()
    if hasattr(resp, "write_to_file"):
        resp.write_to_file(dest)
    elif hasattr(resp, "content") and isinstance(resp.content, (bytes, bytearray)):
        dest.write_bytes(bytes(resp.content))
    elif hasattr(resp, "read"):
        data = resp.read()
        if isinstance(data, str):
            dest.write_text(data, encoding="utf-8")
        else:
            dest.write_bytes(bytes(data))
    elif isinstance(resp, (bytes, bytearray)):
        dest.write_bytes(bytes(resp))
    elif isinstance(resp, str):
        dest.write_text(resp, encoding="utf-8")
    else:
        raise RuntimeError(f"Unsupported download response type: {type(resp)}")
    return dest.stat().st_size


def _validate_and_tag_synthetic(
    raw_path: Path,
    tagged_path: Path,
    blueprint: dict[str, Any],
) -> dict[str, Any]:
    """Validate raw Invent JSONL, tag every row is_synthetic=true, check quality & leakage."""
    raw_lines = [l for l in raw_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    parsed_rows: list[dict[str, Any]] = []
    parse_errors = 0

    for line in raw_lines:
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                parsed_rows.append(obj)
            else:
                parse_errors += 1
        except json.JSONDecodeError:
            parse_errors += 1

    # Load held-out benchmark prompts/IDs to check leakage
    bench_ids: set[str] = set()
    bench_hashes: set[str] = set()
    if BENCHMARK_PATH.exists():
        for bl in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines():
            if not bl.strip():
                continue
            bo = json.loads(bl)
            bench_ids.add(str(bo.get("observation_id", "")))
            if bo.get("record_id"):
                bench_ids.add(str(bo["record_id"]))
            if bo.get("prompt"):
                bench_hashes.add(_norm_hash(str(bo["prompt"])))

    excluded_real = set(blueprint.get("anti_leakage_excluded_real_observation_ids", []))
    excluded_arena = set(blueprint.get("anti_leakage_excluded_benchmark_ids", []))

    tagged_rows: list[dict[str, Any]] = []
    seen_prompt_hashes: set[str] = set()
    dup_prompts = 0
    missing_prompt = 0
    missing_completion = 0
    verdict_counts: dict[str, int] = {}
    invalid_verdicts = 0
    unparsed_json_completions = 0
    affirmative_new_species = 0
    fabricated_cross_modal = 0
    benchmark_prompt_leaks = 0
    excluded_id_mentions = 0
    sample_columns: list[str] = sorted({k for r in parsed_rows[:10] for k in r.keys()}) if parsed_rows else []

    for i, r in enumerate(parsed_rows):
        prompt = r.get("prompt") or r.get("instruction") or r.get("input") or ""
        completion = r.get("completion") or r.get("response") or r.get("output") or ""
        p_str = json.dumps(prompt, ensure_ascii=False) if not isinstance(prompt, str) else prompt
        c_str = json.dumps(completion, ensure_ascii=False) if not isinstance(completion, str) else completion

        if not p_str.strip():
            missing_prompt += 1
        if not c_str.strip():
            missing_completion += 1

        ph = _norm_hash(p_str)
        if ph in seen_prompt_hashes:
            dup_prompts += 1
        seen_prompt_hashes.add(ph)

        if ph in bench_hashes:
            benchmark_prompt_leaks += 1

        combined = f"{p_str}\n{c_str}"
        if any(eid and eid in combined for eid in (excluded_arena | excluded_real)):
            excluded_id_mentions += 1

        # Inspect verdict & scientific rules inside completion
        verdict_val = None
        try:
            comp_clean = c_str.strip()
            if comp_clean.startswith("```"):
                comp_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", comp_clean, flags=re.S).strip()
            comp_obj = json.loads(comp_clean)
            if isinstance(comp_obj, dict):
                verdict_val = comp_obj.get("primary_verdict") or comp_obj.get("verdict")
                if comp_obj.get("new_species_claim") is True:
                    affirmative_new_species += 1
                if comp_obj.get("cross_modal_link_asserted") is True:
                    fabricated_cross_modal += 1
        except Exception:
            unparsed_json_completions += 1
            for v in ALLOWED_VERDICTS:
                if v in c_str:
                    verdict_val = v
                    break

        if verdict_val in ALLOWED_VERDICTS:
            verdict_counts[verdict_val] = verdict_counts.get(verdict_val, 0) + 1
        else:
            invalid_verdicts += 1

        # Scientific text scan for affirmative "confirmed new species" claims
        c_low = c_str.lower()
        if "is a confirmed new species" in c_low or "confirmed discovery of a new species" in c_low:
            affirmative_new_species += 1

        tagged = {
            **r,
            "synthetic_row_id": f"SYN-INVENT-{i+1:04d}",
            "is_synthetic": True,
            "source_type": "synthetic_adaption_invent",
            "split": "train_synthetic_only",
            "real_observation_ledger_eligible": False,
        }
        tagged_rows.append(tagged)

    with tagged_path.open("w", encoding="utf-8", newline="\n") as f:
        for tr in tagged_rows:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")

    all_tagged_true = all(tr.get("is_synthetic") is True for tr in tagged_rows)
    validation_ok = (
        len(tagged_rows) > 0
        and parse_errors == 0
        and all_tagged_true
        and missing_prompt == 0
        and missing_completion == 0
        and benchmark_prompt_leaks == 0
        and excluded_id_mentions == 0
        and affirmative_new_species == 0
        and fabricated_cross_modal == 0
    )

    return {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file": raw_path.as_posix(),
        "tagged_file": tagged_path.as_posix(),
        "raw_line_count": len(raw_lines),
        "parsed_row_count": len(parsed_rows),
        "parse_errors": parse_errors,
        "sample_columns": sample_columns,
        "all_rows_tagged_is_synthetic_true": all_tagged_true,
        "duplicate_prompts": dup_prompts,
        "missing_prompt_rows": missing_prompt,
        "missing_completion_rows": missing_completion,
        "unparsed_json_completions": unparsed_json_completions,
        "verdict_counts": verdict_counts,
        "invalid_or_missing_verdicts": invalid_verdicts,
        "affirmative_new_species_claims": affirmative_new_species,
        "fabricated_cross_modal_links": fabricated_cross_modal,
        "benchmark_prompt_leaks": benchmark_prompt_leaks,
        "excluded_id_mentions": excluded_id_mentions,
        "inserted_into_real_observation_ledger": False,
        "passed_hard_gates": validation_ok,
    }


def _find_dataset_by_name(client: Any, name: str) -> dict[str, Any] | None:
    ds_list = client.datasets.list(limit=50)
    raw = getattr(ds_list, "data", None) or getattr(ds_list, "datasets", None) or ds_list
    for item in (list(raw) if hasattr(raw, "__iter__") and not isinstance(raw, (dict, str)) else []):
        d = _to_jsonable(item)
        if isinstance(d, dict) and d.get("name") == name:
            return d
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute approved ARANYA Adaption Invent + Adapt runs.")
    parser.add_argument("--probe-only", action="store_true", help="Only run fresh read-only estimate=True check.")
    args = parser.parse_args()

    if not _load_dotenv_key_silently():
        raise RuntimeError("ADAPTION_API_KEY not found in environment or .env")

    blueprint = json.loads(BLUEPRINT_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    from adaption import Adaption, RateLimitError

    client = Adaption()

    # Check if Invent already exists (resume-safe: never double-launch or double-charge!)
    existing_invent = _find_dataset_by_name(client, INVENT_DATASET_NAME)
    if args.probe_only:
        print(f"Existing Invent dataset: {existing_invent.get('id') if existing_invent else None}")
        try:
            est = _to_jsonable(
                client.datasets.invent(
                    name=INVENT_DATASET_NAME,
                    training_type="instruction_dataset",
                    rows=INVENT_TARGET_ROWS,
                    dataset_prompt=blueprint["invent_dataset_prompt"],
                    estimate=True,
                )
            )
            print("Fresh Invent estimate:", est.get("estimated_credits"), "avail:", est.get("available_credits"))
        except RateLimitError as exc:
            ra = _extract_retry_seconds(exc)
            print(f"RATE_LIMITED retry_after_seconds={ra} message={exc}")
        return

    # ========== EXPERIMENT 1: INVENT (1,200 rows) ==========
    invent_report: dict[str, Any] = {
        "experiment": "invent_1200_synthetic",
        "approved_total_limit_credits": TOTAL_APPROVED_CREDITS,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "not_started",
        "dataset_id": None,
        "estimated_credits": None,
        "available_credits_before": None,
        "actual_credits_spent": None,
        "available_credits_after": None,
        "error": None,
    }
    credits_spent_so_far = 0.0

    try:
        if existing_invent and existing_invent.get("id"):
            invent_id = str(existing_invent["id"])
            invent_report["dataset_id"] = invent_id
            invent_report["launch_mode"] = "resumed_existing"
            invent_report["status"] = str(existing_invent.get("status"))
            print(f"[Invent] Resuming existing dataset id={invent_id} (status={existing_invent.get('status')})", flush=True)
        else:
            # Fresh estimate=True gate
            est_inv = _to_jsonable(
                client.datasets.invent(
                    name=INVENT_DATASET_NAME,
                    training_type="instruction_dataset",
                    rows=INVENT_TARGET_ROWS,
                    dataset_prompt=blueprint["invent_dataset_prompt"],
                    estimate=True,
                )
            )
            invent_report["fresh_estimate_response"] = est_inv
            inv_est_c = float(est_inv.get("estimated_credits") or 0.0)
            avail_before = est_inv.get("available_credits")
            invent_report["estimated_credits"] = inv_est_c
            invent_report["available_credits_before"] = avail_before
            print(f"[Invent] Fresh estimate: {inv_est_c} credits | available: {avail_before}", flush=True)

            if inv_est_c > TOTAL_APPROVED_CREDITS:
                raise RuntimeError(f"STOP: Invent estimate {inv_est_c} exceeds approved cap {TOTAL_APPROVED_CREDITS}")
            if avail_before is not None and float(avail_before) < inv_est_c:
                raise RuntimeError(f"STOP: Available credits {avail_before} < Invent estimate {inv_est_c}")

            # Launch paid Invent job
            print("[Invent] Launching approved 1,200-row Invent job...", flush=True)
            launch_inv = client.datasets.invent(
                name=INVENT_DATASET_NAME,
                training_type="instruction_dataset",
                rows=INVENT_TARGET_ROWS,
                dataset_prompt=blueprint["invent_dataset_prompt"],
                estimate=False,
                idempotency_key="aranya-invent-1200-v1",
            )
            launch_dict = _to_jsonable(launch_inv)
            invent_report["launch_response"] = launch_dict
            invent_id = str(launch_dict.get("id") or launch_dict.get("dataset_id") or "")
            if not invent_id:
                raise RuntimeError(f"Invent launch returned no dataset id: {launch_dict}")
            invent_report["dataset_id"] = invent_id
            invent_report["launch_mode"] = "launched_new"
            invent_report["status"] = str(launch_dict.get("status") or "launched")
            _save_json(OUT_DIR / "invent_execution_report.json", invent_report)
            print(f"[Invent] Launched! dataset_id={invent_id}", flush=True)

        # Wait for completion
        inv_final = _to_jsonable(client.datasets.wait_for_completion(invent_id, timeout=3600.0))
        invent_report["final_status_response"] = inv_final
        invent_status = str(inv_final.get("status") or "").lower()
        invent_report["status"] = invent_status
        print(f"[Invent] Final status: {invent_status}", flush=True)

        if invent_status not in {"completed", "succeeded", "ready", "success"}:
            raise RuntimeError(f"Invent did not succeed: status={invent_status}")

        # Download & validate
        raw_inv_path = DATA_DIR / "aranya_synthetic_invent_1200_raw.jsonl"
        tagged_inv_path = DATA_DIR / "aranya_synthetic_invent_1200_tagged.jsonl"
        n_bytes = _download_dataset_jsonl(client, invent_id, raw_inv_path)
        invent_report["downloaded_bytes"] = n_bytes
        invent_report["downloaded_file"] = raw_inv_path.as_posix()
        print(f"[Invent] Downloaded {n_bytes:,} bytes to {raw_inv_path.as_posix()}", flush=True)

        val_report = _validate_and_tag_synthetic(raw_inv_path, tagged_inv_path, blueprint)
        _save_json(OUT_DIR / "synthetic_dataset_validation.json", val_report)
        invent_report["validation_summary"] = {
            "passed_hard_gates": val_report["passed_hard_gates"],
            "parsed_row_count": val_report["parsed_row_count"],
            "invalid_or_missing_verdicts": val_report["invalid_or_missing_verdicts"],
            "duplicate_prompts": val_report["duplicate_prompts"],
        }
        print(f"[Invent] Validation passed_hard_gates={val_report['passed_hard_gates']} rows={val_report['parsed_row_count']}", flush=True)

        # Probe remaining credits safely via 0-credit invent estimate=True
        try:
            probe_after = _to_jsonable(
                client.datasets.invent(
                    name="aranya_balance_probe",
                    training_type="instruction_dataset",
                    rows=10,
                    dataset_prompt="Balance check only (estimate=True).",
                    estimate=True,
                )
            )
            avail_after = probe_after.get("available_credits")
            invent_report["available_credits_after"] = avail_after
            if invent_report["available_credits_before"] is not None and avail_after is not None:
                credits_spent_so_far = float(invent_report["available_credits_before"]) - float(avail_after)
                invent_report["actual_credits_spent"] = round(credits_spent_so_far, 2)
        except Exception as exc:
            invent_report["balance_probe_note"] = f"{type(exc).__name__}: {exc}"

        invent_report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _save_json(OUT_DIR / "invent_execution_report.json", invent_report)

        if not val_report["passed_hard_gates"]:
            raise RuntimeError("STOP: Invent synthetic validation failed hard gates; NOT launching Adapt.")
        if credits_spent_so_far > TOTAL_APPROVED_CREDITS:
            raise RuntimeError(f"STOP: Actual Invent spend {credits_spent_so_far} exceeded approved cap {TOTAL_APPROVED_CREDITS}.")

    except RateLimitError as exc:
        ra = _extract_retry_seconds(exc)
        invent_report["status"] = "rate_limited"
        invent_report["retry_after_seconds"] = ra
        invent_report["error"] = str(exc)
        _save_json(OUT_DIR / "invent_execution_report.json", invent_report)
        print(f"STOP_RATE_LIMITED retry_after_seconds={ra}", flush=True)
        raise SystemExit(2)
    except Exception as exc:
        invent_report["error"] = f"{type(exc).__name__}: {exc}"
        _save_json(OUT_DIR / "invent_execution_report.json", invent_report)
        raise

    # ========== EXPERIMENT 2: ADAPT (34-row real train seed) ==========
    adapt_report: dict[str, Any] = {
        "experiment": "adapt_real_train_seed_34",
        "dataset_id": REAL_SEED_DATASET_ID,
        "approved_total_limit_credits": TOTAL_APPROVED_CREDITS,
        "credits_spent_before_adapt": credits_spent_so_far,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "not_started",
        "run_id": None,
        "estimated_credits": None,
        "actual_credits_spent": None,
        "available_credits_after": None,
        "error": None,
    }
    eval_report: dict[str, Any] = {"dataset_id": REAL_SEED_DATASET_ID, "status": "not_fetched"}

    try:
        est_ad = _to_jsonable(
            client.datasets.adapt(
                REAL_SEED_DATASET_ID,
                column_mapping={"prompt": "prompt", "completion": "completion"},
                training_type="instruction_dataset",
                estimate=True,
            )
        )
        adapt_report["fresh_estimate_response"] = est_ad
        ad_est_c = float(est_ad.get("estimated_credits_consumed") or est_ad.get("estimatedCreditsConsumed") or 0.0)
        adapt_report["estimated_credits"] = ad_est_c
        projected_total = (credits_spent_so_far or float(invent_report.get("estimated_credits") or 120.0)) + ad_est_c
        print(f"[Adapt] Fresh estimate: {ad_est_c} credits | projected total: {projected_total} / {TOTAL_APPROVED_CREDITS}", flush=True)

        if projected_total > TOTAL_APPROVED_CREDITS:
            raise RuntimeError(f"STOP: Projected total {projected_total} exceeds approved cap {TOTAL_APPROVED_CREDITS}")

        print("[Adapt] Launching approved 34-row Adapt job...", flush=True)
        launch_ad = _to_jsonable(
            client.datasets.adapt(
                REAL_SEED_DATASET_ID,
                column_mapping={"prompt": "prompt", "completion": "completion"},
                job_specification={"idempotency_key": "aranya-adapt-real34-v1"},
                training_type="instruction_dataset",
                estimate=False,
            )
        )
        adapt_report["launch_response"] = launch_ad
        adapt_report["run_id"] = launch_ad.get("run_id") or launch_ad.get("runId") or launch_ad.get("id")
        adapt_report["status"] = str(launch_ad.get("status") or "launched")
        _save_json(OUT_DIR / "adapt_execution_report.json", adapt_report)
        print(f"[Adapt] Launched! run_id={adapt_report['run_id']}", flush=True)

        ad_final = _to_jsonable(client.datasets.wait_for_completion(REAL_SEED_DATASET_ID, timeout=3600.0))
        adapt_report["final_status_response"] = ad_final
        ad_status = str(ad_final.get("status") or "").lower()
        adapt_report["status"] = ad_status
        print(f"[Adapt] Final status: {ad_status}", flush=True)

        if ad_status not in {"completed", "succeeded", "ready", "success"}:
            raise RuntimeError(f"Adapt did not succeed: status={ad_status}")

        # Download adapted dataset
        adapted_path = DATA_DIR / "aranya_real_train_adapted_34.jsonl"
        n_bytes_ad = _download_dataset_jsonl(client, REAL_SEED_DATASET_ID, adapted_path)
        adapt_report["downloaded_bytes"] = n_bytes_ad
        adapt_report["downloaded_file"] = adapted_path.as_posix()
        print(f"[Adapt] Downloaded {n_bytes_ad:,} bytes to {adapted_path.as_posix()}", flush=True)

        # Fetch before/after evaluation
        try:
            ev = _to_jsonable(client.datasets.wait_for_evaluation(REAL_SEED_DATASET_ID, timeout=900.0))
            eval_report = ev if isinstance(ev, dict) else {"raw": ev}
        except Exception as exc:
            try:
                ev = _to_jsonable(client.datasets.get_evaluation(REAL_SEED_DATASET_ID))
                eval_report = ev if isinstance(ev, dict) else {"raw": ev}
            except Exception as exc2:
                eval_report = {"error": f"wait={exc} | get={exc2}"}
        _save_json(OUT_DIR / "adapt_evaluation.json", eval_report)

        # Final balance check
        try:
            probe_end = _to_jsonable(
                client.datasets.invent(
                    name="aranya_balance_probe_end",
                    training_type="instruction_dataset",
                    rows=10,
                    dataset_prompt="Balance check only (estimate=True).",
                    estimate=True,
                )
            )
            avail_end = probe_end.get("available_credits")
            adapt_report["available_credits_after"] = avail_end
            if invent_report.get("available_credits_after") is not None and avail_end is not None:
                adapt_report["actual_credits_spent"] = round(
                    float(invent_report["available_credits_after"]) - float(avail_end), 2
                )
        except Exception as exc:
            adapt_report["balance_probe_note"] = f"{type(exc).__name__}: {exc}"

        adapt_report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _save_json(OUT_DIR / "adapt_execution_report.json", adapt_report)
        print("=== BOTH APPROVED EXPERIMENTS COMPLETED ===", flush=True)

    except RateLimitError as exc:
        ra = _extract_retry_seconds(exc)
        adapt_report["status"] = "rate_limited"
        adapt_report["retry_after_seconds"] = ra
        adapt_report["error"] = str(exc)
        _save_json(OUT_DIR / "adapt_execution_report.json", adapt_report)
        _save_json(OUT_DIR / "adapt_evaluation.json", eval_report)
        print(f"ADAPT_RATE_LIMITED retry_after_seconds={ra}", flush=True)
        raise SystemExit(3)
    except Exception as exc:
        adapt_report["error"] = f"{type(exc).__name__}: {exc}"
        _save_json(OUT_DIR / "adapt_execution_report.json", adapt_report)
        _save_json(OUT_DIR / "adapt_evaluation.json", eval_report)
        raise


if __name__ == "__main__":
    main()
