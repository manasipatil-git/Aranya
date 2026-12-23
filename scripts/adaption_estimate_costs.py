"""Upload ARANYA's 34-row real train seed (free) and fetch ZERO-CREDIT estimate=True quotes.

Guarantees:
- NEVER spends credits or launches paid jobs.
- NEVER calls `autoscientist.create()`.
- NEVER uploads the held-out benchmark (`aranya_benchmark_heldout.jsonl`).
- NEVER prints API keys or secrets.
- NEVER modifies Person 1, Person 2, Person 3, or Falsification Engine outputs.

Outputs:
- outputs/adaption/cost_estimates_report.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEED_PATH = PROJECT_ROOT / "data" / "adaption" / "aranya_train_seed.jsonl"
BLUEPRINT_PATH = PROJECT_ROOT / "data" / "adaption" / "synthetic_challenge_blueprint.json"
OUT_PATH = PROJECT_ROOT / "outputs" / "adaption" / "cost_estimates_report.json"

SEED_DATASET_NAME = "aranya_real_train_seed_34"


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


def main() -> None:
    if not _load_dotenv_key_silently():
        raise RuntimeError("ADAPTION_API_KEY not found in environment or .env")
    if not SEED_PATH.exists():
        raise FileNotFoundError(f"Seed file missing: {SEED_PATH}")
    if not BLUEPRINT_PATH.exists():
        raise FileNotFoundError(f"Blueprint missing: {BLUEPRINT_PATH}")

    blueprint = json.loads(BLUEPRINT_PATH.read_text(encoding="utf-8"))

    from adaption import Adaption

    client = Adaption()

    # Check if seed dataset was already uploaded to avoid duplicates
    existing_id = None
    existing_info = None
    ds_list = client.datasets.list(limit=50)
    raw_items = getattr(ds_list, "data", None) or getattr(ds_list, "datasets", None) or ds_list
    for item in (list(raw_items) if hasattr(raw_items, "__iter__") and not isinstance(raw_items, (dict, str)) else []):
        d = _to_jsonable(item)
        if isinstance(d, dict) and d.get("name") == SEED_DATASET_NAME:
            existing_id = d.get("id") or d.get("dataset_id")
            existing_info = d
            break

    if existing_id:
        dataset_id = str(existing_id)
        upload_status = "reused_existing"
        upload_response = existing_info
        print(f"Reusing existing dataset: {SEED_DATASET_NAME} (id={dataset_id})", flush=True)
    else:
        print(f"Uploading {SEED_PATH.name} (34 real train rows, 0-credit upload)...", flush=True)
        resp = client.datasets.upload_file(
            SEED_PATH,
            name=SEED_DATASET_NAME,
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        upload_response = _to_jsonable(resp)
        dataset_id = str(
            upload_response.get("dataset_id")
            or upload_response.get("id")
            or (upload_response.get("dataset") or {}).get("id")
            or ""
        )
        upload_status = "uploaded_new"
        print(f"Uploaded dataset ID: {dataset_id}", flush=True)

    # Fetch dataset status metadata (read-only)
    ds_detail = None
    try:
        ds_detail = _to_jsonable(client.datasets.get(dataset_id))
    except Exception as exc:
        ds_detail = {"error": f"{type(exc).__name__}: {exc}"}

    # Zero-credit estimate=True checks for all 5 requested operations
    estimates: dict[str, Any] = {}
    calls = [
        (
            "invent_1200_blueprint",
            lambda: client.datasets.invent(
                name="aranya_synthetic_challenge_1200",
                training_type="instruction_dataset",
                rows=1200,
                dataset_prompt=blueprint["invent_dataset_prompt"],
                estimate=True,
            ),
        ),
        (
            "adapt_real_seed_34",
            lambda: client.datasets.adapt(
                dataset_id,
                column_mapping={"prompt": "prompt", "completion": "completion"},
                training_type="instruction_dataset",
                estimate=True,
            ),
        ),
        (
            "augment_domain_500_general_500",
            lambda: client.datasets.augment(
                dataset_id,
                domain_rows=500,
                general_rows=500,
                training_type="instruction_dataset",
                estimate=True,
            ),
        ),
        (
            "expand_500_rows",
            lambda: client.datasets.expand(
                dataset_id,
                rows=500,
                training_type="instruction_dataset",
                estimate=True,
            ),
        ),
        (
            "extend_trajectories_seed_34",
            lambda: client.datasets.extend_trajectories(
                dataset_id,
                column_mapping={"prompt": "prompt", "completion": "completion"},
                estimate=True,
            ),
        ),
    ]

    for op_name, fn in calls:
        try:
            res = _to_jsonable(fn())
            estimates[op_name] = res
            est_c = res.get("estimated_credits") if isinstance(res, dict) else None
            if est_c is None and isinstance(res, dict):
                est_c = res.get("estimated_credits_consumed")
            avail_c = res.get("available_credits") if isinstance(res, dict) else None
            print(f"  ESTIMATE {op_name:32s} -> est={est_c}, avail={avail_c}", flush=True)
        except Exception as exc:
            estimates[op_name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  ESTIMATE {op_name:32s} -> ERROR: {type(exc).__name__}: {exc}", flush=True)

    # Record available balance from any successful estimate
    available_credits = None
    for v in estimates.values():
        if isinstance(v, dict) and v.get("available_credits") is not None:
            available_credits = v.get("available_credits")
            break

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "credits_spent": 0,
        "paid_jobs_launched": False,
        "autoscientist_create_called": False,
        "seed_file": "data/adaption/aranya_train_seed.jsonl",
        "seed_row_count": 34,
        "heldout_benchmark_uploaded": False,
        "dataset_id": dataset_id,
        "dataset_name": SEED_DATASET_NAME,
        "upload_status": upload_status,
        "upload_response": upload_response,
        "dataset_detail": ds_detail,
        "available_credits": available_credits,
        "estimates": estimates,
        "recommended_next_operation": (
            "1) Run `datasets.invent` (1,200 rows, blueprint prompt) first after verifying its exact credit estimate "
            "against available balance (`1,000.0` live credits) — remember to tag every output row `is_synthetic=true`. "
            "2) Optionally run `datasets.adapt` on the 34-row real seed (`dataset_id`) if cost is tiny, keeping real vs synthetic separate. "
            "3) Check exact AutoScientist SFT LoRA cost for `Qwen/Qwen3.5-2B` inside the Adaption web UI BEFORE launching training."
        ),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH.as_posix()}")
    print(f"Available credits: {available_credits} | Credits spent: 0")


if __name__ == "__main__":
    main()
