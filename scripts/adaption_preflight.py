"""Safe, zero-credit authenticated preflight checker for Adaption AI in ARANYA.

Guarantees:
- NEVER spends credits or launches paid jobs (NEVER calls autoscientist.create()).
- Only invokes read-only endpoints + `estimate=True` dry-run pricing checks.
- NEVER prints, logs, or writes API keys or secret values.
- NEVER modifies existing Person 1, Person 2, Person 3, or Falsification outputs.

Reads `ADAPTION_API_KEY` from:
  1. Process environment (`$env:ADAPTION_API_KEY`)
  2. Local gitignored `.env` file (`ADAPTION_API_KEY=...`)

Usage:
    python scripts/adaption_preflight.py
    python scripts/adaption_preflight.py --output outputs/adaption/preflight_report.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata as im
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "adaption" / "preflight_report.json"

ARANYA_INVENT_PROMPT = (
    "Generate biodiversity falsification-reasoning instruction examples for ARANYA, a scientific "
    "decision-support system. Each prompt provides structured audio (BirdNET v2.4) or camera-trap "
    "(MegaDetector V6 + BioCLIP 2) evidence records and metadata limitations. Each completion must: "
    "(1) actively test alternative explanations (signal quality, known species, non-wildlife/artefact, "
    "repeatability, cluster stability, ecological context); (2) return strictly one of four verdicts: "
    "known_species, noise_or_artefact, candidate_biological_pattern, ambiguous_insufficient_evidence; "
    "(3) treat missing/unavailable evidence as not_available (never a failed biological hypothesis); "
    "(4) never fabricate cross-modal links between independent datasets; (5) never declare a confirmed "
    "new species or invent numerical confidence scores."
)


def _to_jsonable(obj: Any) -> Any:
    """Safely convert SDK pydantic/dataclass objects into plain JSON-serializable data."""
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


def _load_dotenv_key_silently() -> bool:
    """If ADAPTION_API_KEY is absent in env, load ONLY that key from local `.env` without printing."""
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
    # Fallback: single raw token line with no `=` prefix
    if len(lines) == 1 and "=" not in lines[0] and " " not in lines[0] and len(lines[0]) >= 20:
        os.environ["ADAPTION_API_KEY"] = lines[0].strip('"').strip("'")
        return True
    return False


def inspect_local_repo() -> dict[str, Any]:
    git_head = "unknown"
    git_branch = "unknown"
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        git_branch = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        pass

    status_path = PROJECT_ROOT / "outputs" / "falsification" / "system_status.json"
    sys_status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    fr_path = PROJECT_ROOT / "outputs" / "falsification" / "falsification_results.csv"
    vd_path = PROJECT_ROOT / "outputs" / "falsification" / "verdicts.csv"
    iq_path = PROJECT_ROOT / "outputs" / "falsification" / "investigation_queue.csv"

    return {
        "git_branch": git_branch,
        "git_head": git_head,
        "python_version": sys.version.split()[0],
        "total_observations": sys_status.get("total_observations"),
        "audio_observations": sys_status.get("audio_observations"),
        "image_observations": sys_status.get("image_observations"),
        "audio_embedding_is_perch": sys_status.get("audio_embedding_is_perch"),
        "bioclip_available": (sys_status.get("bioclip_status") or {}).get("available"),
        "bioclip_shape": (sys_status.get("bioclip_status") or {}).get("shape"),
        "cross_modal_links": sys_status.get("cross_modal_links"),
        "validation_issue_count": sys_status.get("validation_issue_count"),
        "verdict_counts": sys_status.get("verdict_counts"),
        "falsification_result_rows": len(pd.read_csv(fr_path)) if fr_path.exists() else None,
        "verdict_rows": len(pd.read_csv(vd_path)) if vd_path.exists() else None,
        "investigation_queue_rows": len(pd.read_csv(iq_path)) if iq_path.exists() else None,
    }


def check_sdk_and_credentials() -> dict[str, Any]:
    installed = importlib.util.find_spec("adaption") is not None
    sdk_version = None
    sdk_capabilities: dict[str, Any] = {}
    if installed:
        try:
            sdk_version = im.version("adaption")
        except im.PackageNotFoundError:
            sdk_version = "unknown"
        try:
            from adaption import Adaption
            from adaption.resources import autoscientist, datasets

            sdk_capabilities = {
                "client_resources": [
                    x for x in ["datasets", "autoscientist", "models", "training_models", "responses", "chat", "stacks", "tools", "billing", "credits", "account"]
                    if getattr(Adaption, x, None) is not None
                ],
                "dedicated_credits_endpoint_in_sdk": False,
                "dataset_methods": {
                    name: hasattr(datasets.DatasetsResource, name)
                    for name in [
                        "list", "create", "upload_file", "invent", "invent_domains",
                        "adapt", "run", "augment", "expand", "translate", "localize",
                        "extend_trajectories", "get_evaluation", "get_preprocessing_credits",
                    ]
                },
                "autoscientist_methods": {
                    name: hasattr(autoscientist.AutoscientistResource, name)
                    for name in ["list_models", "list", "get", "recommend_hyperparams", "create", "download"]
                },
                "autoscientist_create_supports_estimate": "estimate" in autoscientist.AutoscientistResource.create.__code__.co_varnames,
            }
        except Exception as exc:
            sdk_capabilities = {"inspection_error": f"{type(exc).__name__}: {exc}"}

    has_process_key = bool(os.environ.get("ADAPTION_API_KEY"))
    dotenv_exists = (PROJECT_ROOT / ".env").exists()
    loaded_from_dotenv = False
    if not has_process_key and dotenv_exists:
        loaded_from_dotenv = _load_dotenv_key_silently()

    key_available = bool(os.environ.get("ADAPTION_API_KEY"))
    return {
        "sdk_installed": installed,
        "sdk_version": sdk_version,
        "sdk_capabilities": sdk_capabilities,
        "api_key_in_process_env": has_process_key,
        "dotenv_exists": dotenv_exists,
        "api_key_loaded_from_dotenv": loaded_from_dotenv,
        "api_key_available_now": key_available,
        "ready_for_live_api_call": installed and key_available,
    }


def _extract_credit_fields(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    return {
        k: v for k, v in data.items()
        if any(tok in k.lower() for tok in ("credit", "balance", "cost", "duration", "time", "eta", "row", "sufficient", "allow"))
    }


def run_live_readonly_preflight(env_check: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "attempted": False,
        "authenticated": False,
        "datasets_count": None,
        "datasets": [],
        "invent_domains": None,
        "autoscientist_models": [],
        "autoscientist_runs_count": None,
        "training_models": [],
        "hosted_models": [],
        "estimates": {},
        "credits_observed": {},
        "errors": [],
    }
    if not env_check["ready_for_live_api_call"]:
        missing = []
        if not env_check["sdk_installed"]:
            missing.append("SDK `adaption` not installed")
        if not env_check["api_key_available_now"]:
            missing.append("`ADAPTION_API_KEY` not visible in this shell process or `.env`")
        result["errors"].append("Skipped live auth: " + "; ".join(missing))
        return result

    result["attempted"] = True
    try:
        from adaption import Adaption

        client = Adaption()

        # 1 & 2. Verify auth & list datasets
        ds_resp = client.datasets.list(limit=50)
        raw_items = getattr(ds_resp, "data", None) or getattr(ds_resp, "datasets", None) or ds_resp
        items = list(raw_items) if hasattr(raw_items, "__iter__") and not isinstance(raw_items, (dict, str)) else []
        result["authenticated"] = True
        result["datasets_count"] = len(items)
        for item in items:
            d = _to_jsonable(item)
            if isinstance(d, dict):
                result["datasets"].append(
                    {
                        "id": d.get("id") or d.get("dataset_id"),
                        "name": d.get("name"),
                        "status": d.get("status"),
                        "row_count": d.get("row_count") or d.get("rows"),
                        "training_type": d.get("training_type"),
                    }
                )

        # 3. Read-only invent domains
        try:
            dom = client.datasets.invent_domains()
            result["invent_domains"] = _to_jsonable(dom)
        except Exception as exc:
            result["errors"].append(f"invent_domains: {type(exc).__name__}: {exc}")

        # 4. AutoScientist models & existing runs
        try:
            as_models = client.autoscientist.list_models()
            result["autoscientist_models"] = _to_jsonable(as_models)
        except Exception as exc:
            result["errors"].append(f"autoscientist.list_models: {type(exc).__name__}: {exc}")

        try:
            as_runs = client.autoscientist.list(limit=20)
            as_items = getattr(as_runs, "data", None) or getattr(as_runs, "experiments", None) or as_runs
            result["autoscientist_runs_count"] = len(list(as_items)) if hasattr(as_items, "__iter__") and not isinstance(as_items, (dict, str)) else 0
        except Exception as exc:
            result["errors"].append(f"autoscientist.list: {type(exc).__name__}: {exc}")

        # 5. Training & hosted models
        try:
            result["training_models"] = _to_jsonable(client.training_models.list())
        except Exception as exc:
            result["errors"].append(f"training_models.list: {type(exc).__name__}: {exc}")

        try:
            result["hosted_models"] = _to_jsonable(client.models.list())
        except Exception as exc:
            result["errors"].append(f"models.list: {type(exc).__name__}: {exc}")

        # 6. ZERO-CREDIT estimate=True checks for Invent (1,000 & 1,200 rows)
        for n_rows in (1000, 1200):
            key = f"invent_instruction_{n_rows}"
            try:
                est = client.datasets.invent(
                    name=f"aranya_estimate_probe_{n_rows}",
                    training_type="instruction_dataset",
                    rows=n_rows,
                    dataset_prompt=ARANYA_INVENT_PROMPT,
                    estimate=True,
                )
                est_dict = _to_jsonable(est)
                result["estimates"][key] = est_dict
                cf = _extract_credit_fields(est_dict)
                if cf:
                    result["credits_observed"][key] = cf
            except Exception as exc:
                result["estimates"][key] = {"error": f"{type(exc).__name__}: {exc}"}

        # 7. Optional estimate=True for adapt/augment/expand/extend_trajectories ONLY if an existing dataset exists
        if result["datasets"]:
            first_ds = result["datasets"][0]
            ds_id = first_ds.get("id")
            if ds_id:
                for op_name, fn in [
                    ("adapt_existing", lambda: client.datasets.adapt(ds_id, estimate=True)),
                    ("augment_domain_500", lambda: client.datasets.augment(ds_id, domain_rows=500, estimate=True)),
                    ("expand_500", lambda: client.datasets.expand(ds_id, rows=500, estimate=True)),
                    ("extend_trajectories", lambda: client.datasets.extend_trajectories(ds_id, estimate=True)),
                ]:
                    try:
                        est_obj = _to_jsonable(fn())
                        result["estimates"][op_name] = est_obj
                        cf = _extract_credit_fields(est_obj)
                        if cf:
                            result["credits_observed"][op_name] = cf
                    except Exception as exc:
                        result["estimates"][op_name] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            result["estimates"]["existing_dataset_ops"] = (
                "Skipped adapt/augment/expand/extend_trajectories estimate=True because account has 0 datasets uploaded yet. "
                "Upload seed JSONL first (free) to price exact adapt/augment/expand/extend_trajectories operations."
            )

    except Exception as exc:
        result["errors"].append(f"auth_or_client: {type(exc).__name__}: {exc}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe zero-credit Adaption AI authenticated preflight.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON report path.")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    repo_state = inspect_local_repo()
    env_check = check_sdk_and_credentials()
    live = run_live_readonly_preflight(env_check)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "credits_spent": 0,
        "paid_jobs_launched": False,
        "aranya_repo_snapshot": repo_state,
        "sdk_and_credentials": env_check,
        "live_api_inspection": live,
        "notes": [
            "SDK adaption 0.21.0 does not expose a dedicated billing/credits balance resource; credits_available may appear inside estimate=True responses.",
            "autoscientist.create() does NOT accept estimate=True — NEVER invoke it during preflight.",
            "Do not assume 3,750 credits suffices until live estimate=True responses confirm costs.",
        ],
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Preflight report saved:  {out_path.as_posix()}")
    print(f"Credits spent:           0 (zero paid jobs launched)")
    print(f"SDK installed:           {env_check['sdk_installed']} (version={env_check['sdk_version']})")
    print(f"API key visible here:    {env_check['api_key_available_now']} (process={env_check['api_key_in_process_env']}, dotenv={env_check['api_key_loaded_from_dotenv']})")
    print(f"Live API attempted:      {live['attempted']}")
    print(f"Authenticated:           {live['authenticated']}")
    print(f"Datasets count:          {live['datasets_count']}")
    if live["credits_observed"]:
        print("Estimate/credit summary:")
        for k, v in live["credits_observed"].items():
            print(f"  {k}: {v}")
    if live["errors"]:
        print("Notes / errors:")
        for e in live["errors"]:
            print(f"  - {e}")


if __name__ == "__main__":
    main()
