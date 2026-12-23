"""Run ARANYA Phase 4 Discovery & Candidate Biological Patterns Pipeline.

Reads ONLY frozen Phase 2 / 2.1 / 3.1 outputs (never modifies them!).
Writes ALL outputs strictly under `outputs/v3/p4/`.

Guarantees:
- Audio (BirdCLEF 2024 WG) and Image (CCT20 US fauna) run strictly independently.
- Zero dataset labels passed into clustering, stability, falsification, or verdicts.
- Purity and NMI computed STRICTLY post-hoc after clusters & verdicts are frozen.
- Zero synthetic observations allowed in the real evidence ledger.
- Zero cross-modal links, zero Adaption API calls / credits.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.discovery_v3.cluster_falsification import (  # noqa: E402
    ClusterObservation,
    evaluate_clusters_and_outliers,
)
from src.discovery_v3.clustering import (  # noqa: E402
    compute_resampling_stability,
    run_agglomerative_cosine,
    run_hdbscan_cosine,
    run_parameter_sensitivity,
)

OUT_DIR = REPO / "outputs/v3/p4"
N_RESAMPLES = 25
SEED = 42


def post_hoc_cluster_metrics(cluster_labels: np.ndarray, true_labels: list[str]) -> dict[str, Any]:
    """Strictly post-hoc evaluation using ground-truth labels (NEVER used for clustering!)."""
    n = len(cluster_labels)
    non_noise = np.where(cluster_labels != -1)[0]
    if len(non_noise) == 0:
        return {
            "n_observations": n,
            "n_clustered_non_noise": 0,
            "noise_share": 1.0,
            "purity_non_noise": None,
            "nmi_all": 0.0,
            "nmi_non_noise": None,
        }

    # Purity over non-noise clusters
    correct = 0
    for cid in sorted(set(cluster_labels[non_noise].tolist())):
        idx = np.where(cluster_labels == cid)[0]
        cnt = Counter(true_labels[i] for i in idx)
        correct += cnt.most_common(1)[0][1]
    purity = correct / len(non_noise)

    nmi_all = float(normalized_mutual_info_score(true_labels, cluster_labels.tolist()))
    nmi_nn = float(
        normalized_mutual_info_score(
            [true_labels[i] for i in non_noise],
            [int(cluster_labels[i]) for i in non_noise],
        )
    )
    return {
        "n_observations": int(n),
        "n_clustered_non_noise": int(len(non_noise)),
        "noise_share": round(float(np.mean(cluster_labels == -1)), 4),
        "purity_non_noise": round(float(purity), 4),
        "nmi_all": round(nmi_all, 4),
        "nmi_non_noise": round(nmi_nn, 4),
    }


def _parse_hour(ts_val: Any) -> int | None:
    if ts_val is None or pd.isna(ts_val):
        return None
    s = str(ts_val).strip()
    if not s:
        return None
    try:
        dt = pd.to_datetime(s, errors="coerce")
        if pd.isna(dt):
            return None
        return int(dt.hour)
    except Exception:
        return None


def run_audio_discovery() -> dict[str, Any]:
    manifest = pd.read_csv(REPO / "data/v2/audio_manifest.csv")
    emb_npz = np.load(REPO / "outputs/v2/banks/audio_embeddings_v2.npz", allow_pickle=False)
    verdicts = pd.read_csv(REPO / "outputs/v2/open_set/audio_open_set_verdicts.csv")

    id_to_eidx = {str(x): i for i, x in enumerate(emb_npz["observation_ids"].tolist())}
    emb_all = emb_npz["embeddings"].astype(np.float32)

    # Unseen open-set discovery stream (test + held_out_test, n=100; bank NOT mixed in!)
    stream_df = verdicts.merge(
        manifest[["observation_id", "author", "loc_key", "session_group_id", "capture_date", "is_synthetic"]],
        on="observation_id",
        how="left",
    ).reset_index(drop=True)
    stream_vecs = emb_all[[id_to_eidx[str(oid)] for oid in stream_df["observation_id"].tolist()]]

    # Workstreams 1 & 2 (STRICTLY label-free!)
    primary = run_hdbscan_cosine(stream_vecs, min_cluster_size=3, min_samples=2)
    agg = run_agglomerative_cosine(stream_vecs, distance_threshold=0.22)
    sens = run_parameter_sensitivity(
        stream_vecs,
        param_grid=[(3, 2), (4, 2), (5, 2), (5, 3)],
        primary_pair=(3, 2),
    )
    stab = compute_resampling_stability(
        stream_vecs, primary, n_resamples=N_RESAMPLES, subsample_fraction=0.80, seed=SEED
    )

    # Workstreams 3 & 4 (STRICTLY label-free!)
    obs_list = [
        ClusterObservation(
            observation_id=str(r["observation_id"]),
            modality="audio",
            source_id=f"{str(r['author']).strip().lower()}|{str(r['loc_key']).strip()}",
            event_id=str(r["session_group_id"]),
            bank_status=str(r["bank_status"]),
            technical_status=str(r["technical_status"]),
            is_usable_biological=(str(r["technical_status"]) == "ok"),
            is_artefact_or_non_bio=(str(r["primary_verdict"]) == "noise_or_artefact"),
            capture_hour=_parse_hour(r["capture_date"]),
            quality_caution=False,
            is_synthetic=bool(r["is_synthetic"]),
        )
        for r in stream_df.to_dict(orient="records")
    ]
    records, n_synth_excl = evaluate_clusters_and_outliers(
        obs_list, primary.labels.tolist(), stab["per_cluster"]
    )

    # Save cluster membership CSV (label-free columns + post-hoc eval columns clearly prefixed!)
    out_csv = stream_df[["observation_id", "modality", "bank_status", "technical_status", "primary_verdict", "top1_predicted", "proto_margin"]].copy()
    out_csv["cluster_id"] = primary.labels
    out_csv["agg_cluster_id"] = agg.labels
    out_csv["nn_cosine_sim_in_stream"] = primary.mean_sim_to_nearest_other
    out_csv["source_id"] = [o.source_id for o in obs_list]
    out_csv["event_id"] = [o.event_id for o in obs_list]
    out_csv["post_hoc_true_label"] = stream_df["eval_only_true_label"]
    out_csv["post_hoc_is_held_out"] = stream_df["eval_only_is_held_out"]
    out_csv.to_csv(OUT_DIR / "audio_discovery_clusters.csv", index=False)

    # Post-hoc evaluation ONLY (after clusters & verdicts are frozen!)
    post_hoc = post_hoc_cluster_metrics(primary.labels, stream_df["eval_only_true_label"].astype(str).tolist())
    post_hoc_agg = post_hoc_cluster_metrics(agg.labels, stream_df["eval_only_true_label"].astype(str).tolist())

    # Also compute full n=300 exploratory clustering stats (strictly unsupervised + post-hoc)
    full_vecs = emb_all[np.asarray(emb_npz["status"]) == "ok"]
    full_ids = emb_npz["observation_ids"][np.asarray(emb_npz["status"]) == "ok"].tolist()
    m_lbl_map = dict(zip(manifest["observation_id"], manifest["primary_label"]))
    full_hdb = run_hdbscan_cosine(full_vecs, min_cluster_size=4, min_samples=2)
    full_post = post_hoc_cluster_metrics(full_hdb.labels, [str(m_lbl_map[str(oid)]) for oid in full_ids])

    verdict_counts = Counter(r.primary_verdict for r in records)
    return {
        "modality": "audio",
        "dataset": "birdclef-2024_western_ghats",
        "model_name": "BirdNET-v2.4-fp16-litert-fallback",
        "is_perch": False,
        "embedding_dim": int(stream_vecs.shape[1]),
        "n_synthetic_excluded": n_synth_excl,
        "unseen_stream_primary_clustering": primary.summary_dict(),
        "unseen_stream_agglomerative_comparator": agg.summary_dict(),
        "parameter_sensitivity": sens,
        "resampling_stability": stab,
        "cluster_verdict_counts": dict(verdict_counts),
        "n_candidate_clusters": verdict_counts.get("candidate_biological_pattern", 0),
        "post_hoc_metrics_hdbscan": post_hoc,
        "post_hoc_metrics_agglomerative": post_hoc_agg,
        "exploratory_full_manifest_300": {
            "clustering": full_hdb.summary_dict(),
            "post_hoc_metrics": full_post,
        },
        "cluster_records": [r.to_dict() for r in records],
    }


def run_image_discovery() -> dict[str, Any]:
    manifest = pd.read_csv(REPO / "data/v2/image_manifest.csv")
    emb_npz = np.load(REPO / "outputs/v2/banks/image_embeddings_v2.npz", allow_pickle=False)
    verdicts = pd.read_csv(REPO / "outputs/v2/open_set/image_open_set_verdicts.csv")

    id_to_eidx = {str(x): i for i, x in enumerate(emb_npz["observation_ids"].tolist())}
    emb_all = emb_npz["embeddings"].astype(np.float32)

    stream_df = verdicts.merge(
        manifest[["observation_id", "location_id", "seq_id", "capture_timestamp", "is_synthetic"]],
        on="observation_id",
        how="left",
    ).reset_index(drop=True)
    stream_vecs = emb_all[[id_to_eidx[str(oid)] for oid in stream_df["observation_id"].tolist()]]

    primary = run_hdbscan_cosine(stream_vecs, min_cluster_size=5, min_samples=3)
    agg = run_agglomerative_cosine(stream_vecs, distance_threshold=0.22)
    sens = run_parameter_sensitivity(
        stream_vecs,
        param_grid=[(5, 3), (8, 3), (10, 5), (12, 5)],
        primary_pair=(5, 3),
    )
    stab = compute_resampling_stability(
        stream_vecs, primary, n_resamples=N_RESAMPLES, subsample_fraction=0.80, seed=SEED
    )

    obs_list = [
        ClusterObservation(
            observation_id=str(r["observation_id"]),
            modality="image",
            source_id=str(r["location_id"]),
            event_id=str(r["seq_id"]),
            bank_status=str(r["bank_status"]),
            technical_status=str(r["technical_status"]),
            is_usable_biological=(str(r["technical_status"]) == "ok"),
            is_artefact_or_non_bio=(str(r["primary_verdict"]) == "noise_or_artefact"),
            capture_hour=_parse_hour(r["capture_timestamp"]),
            quality_caution=False,
            is_synthetic=bool(r["is_synthetic"]),
        )
        for r in stream_df.to_dict(orient="records")
    ]
    records, n_synth_excl = evaluate_clusters_and_outliers(
        obs_list, primary.labels.tolist(), stab["per_cluster"]
    )

    out_csv = stream_df[["observation_id", "modality", "bank_status", "technical_status", "primary_verdict", "top1_predicted", "nn_sim"]].copy()
    out_csv["cluster_id"] = primary.labels
    out_csv["agg_cluster_id"] = agg.labels
    out_csv["nn_cosine_sim_in_stream"] = primary.mean_sim_to_nearest_other
    out_csv["source_id"] = [o.source_id for o in obs_list]
    out_csv["event_id"] = [o.event_id for o in obs_list]
    out_csv["post_hoc_true_label"] = stream_df["eval_only_true_label"]
    out_csv["post_hoc_is_held_out"] = stream_df["eval_only_is_held_out"]
    out_csv.to_csv(OUT_DIR / "image_discovery_clusters.csv", index=False)

    post_hoc = post_hoc_cluster_metrics(primary.labels, stream_df["eval_only_true_label"].astype(str).tolist())
    post_hoc_agg = post_hoc_cluster_metrics(agg.labels, stream_df["eval_only_true_label"].astype(str).tolist())

    full_vecs = emb_all[np.asarray(emb_npz["status"]) == "ok"]
    full_ids = emb_npz["observation_ids"][np.asarray(emb_npz["status"]) == "ok"].tolist()
    m_lbl_map = dict(zip(manifest["observation_id"], manifest["dataset_species_label"]))
    full_hdb = run_hdbscan_cosine(full_vecs, min_cluster_size=8, min_samples=3)
    full_post = post_hoc_cluster_metrics(full_hdb.labels, [str(m_lbl_map[str(oid)]) for oid in full_ids])

    verdict_counts = Counter(r.primary_verdict for r in records)
    return {
        "modality": "image",
        "dataset": "cct20_us_california_southwest (NOT Western Ghats)",
        "model_name": "imageomics/bioclip-2@2957b322090f9cb17ae72c71981c7218a28d81e0",
        "embedding_dim": int(stream_vecs.shape[1]),
        "n_synthetic_excluded": n_synth_excl,
        "unseen_stream_primary_clustering": primary.summary_dict(),
        "unseen_stream_agglomerative_comparator": agg.summary_dict(),
        "parameter_sensitivity": sens,
        "resampling_stability": stab,
        "cluster_verdict_counts": dict(verdict_counts),
        "n_candidate_clusters": verdict_counts.get("candidate_biological_pattern", 0),
        "post_hoc_metrics_hdbscan": post_hoc,
        "post_hoc_metrics_agglomerative": post_hoc_agg,
        "exploratory_full_manifest_1187": {
            "clustering": full_hdb.summary_dict(),
            "post_hoc_metrics": full_post,
        },
        "cluster_records": [r.to_dict() for r in records],
    }


def write_modality_report(res: dict[str, Any], filename: str) -> None:
    p = res["unseen_stream_primary_clustering"]
    ph = res["post_hoc_metrics_hdbscan"]
    st = res["resampling_stability"]
    ps = res["parameter_sensitivity"]
    lines = [
        f"# ARANYA — Phase 4 {res['modality'].capitalize()} Clustering Report",
        "",
        f"- **Dataset:** `{res['dataset']}`",
        f"- **Model:** `{res['model_name']}` (`{res['embedding_dim']}`-dim)",
        f"- **Synthetic excluded:** `{res['n_synthetic_excluded']}`",
        f"- **Primary algorithm:** `{p['algorithm']}` `{p['params']}`",
        f"- **Unseen stream (`n={p['n_observations']}`):** `{p['n_clusters']}` clusters, `{p['n_noise']}` noise (`noise_share={p['noise_share']:.4f}`)",
        f"- **Parameter sensitivity (mean ARI vs alternates):** `{ps['mean_ari_vs_alternate_params']:.4f}` (min `{ps['min_ari_vs_alternate_params']:.4f}`)",
        f"- **Resampling stability (`{st['n_resamples']}` runs × `{int(st['subsample_fraction']*100)}%`):** mean noise consistency = `{st['noise_assignment_consistency_mean']}`",
        f"- **Cluster verdict counts:** `{res['cluster_verdict_counts']}` (`candidate_biological_pattern={res['n_candidate_clusters']}`)",
        "",
        "> **Zero label leakage:** Dataset labels were NOT used to form clusters, measure stability, run artefact checks, or assign verdicts. Purity and NMI below are computed **strictly post-hoc**.",
        "",
        "## Post-Hoc Evaluation Metrics (Unseen Stream)",
        "",
        f"- **HDBSCAN:** purity (non-noise) = `{ph['purity_non_noise']}`, NMI (all) = `{ph['nmi_all']}`, NMI (non-noise) = `{ph['nmi_non_noise']}`, noise share = `{ph['noise_share']}`",
        f"- **Agglomerative comparator:** purity = `{res['post_hoc_metrics_agglomerative']['purity_non_noise']}`, NMI (all) = `{res['post_hoc_metrics_agglomerative']['nmi_all']}`, noise share = `{res['post_hoc_metrics_agglomerative']['noise_share']}`",
        "",
        "## Cluster-Level Evidence Summary",
        "",
        "| Cluster | Kind | Size | Sources | Unk. Bank % | Persistence | Consistency | Verdict | Failed Gates / Flags |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in res["cluster_records"]:
        sm = r["stability_metrics"]
        notes = "; ".join(r["failed_gates"] + r["artefact_flags"]) or "none"
        lines.append(
            f"| `{r['cluster_id']}` | `{r['record_kind']}` | {r['cluster_size']} | {r['n_independent_sources']} | "
            f"{r['unknown_to_bank_fraction']:.2f} | {sm.get('persistence_jaccard_mean', 0.0):.3f} | "
            f"{sm.get('membership_consistency_mean', 0.0):.3f} | **`{r['primary_verdict']}`** | {notes} |"
        )
    (OUT_DIR / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    aud = run_audio_discovery()
    img = run_image_discovery()
    dt = round(time.perf_counter() - t0, 2)

    write_modality_report(aud, "audio_clustering_report.md")
    write_modality_report(img, "image_clustering_report.md")

    stability_out = {
        "n_resamples": N_RESAMPLES,
        "seed": SEED,
        "audio": aud["resampling_stability"],
        "audio_parameter_sensitivity": aud["parameter_sensitivity"],
        "image": img["resampling_stability"],
        "image_parameter_sensitivity": img["parameter_sensitivity"],
    }
    (OUT_DIR / "stability_analysis.json").write_text(json.dumps(stability_out, indent=2), encoding="utf-8")

    fals_out = {
        "audio_cluster_verdict_counts": aud["cluster_verdict_counts"],
        "image_cluster_verdict_counts": img["cluster_verdict_counts"],
        "audio_clusters": aud["cluster_records"],
        "image_clusters": img["cluster_records"],
    }
    (OUT_DIR / "cluster_falsification_report.json").write_text(json.dumps(fals_out, indent=2), encoding="utf-8")

    candidates = [
        r for r in (aud["cluster_records"] + img["cluster_records"])
        if r["primary_verdict"] == "candidate_biological_pattern"
    ]
    rejected_unknown = [
        r for r in (aud["cluster_records"] + img["cluster_records"])
        if r["record_kind"] == "cluster"
        and r["primary_verdict"] != "candidate_biological_pattern"
        and r["unknown_to_bank_fraction"] >= 0.50
    ]
    cand_doc = {
        "n_candidates_total": len(candidates),
        "n_rejected_unfamiliar_clusters": len(rejected_unknown),
        "honest_note": (
            "Any candidate_biological_pattern represents a recurring, stable, artefact-free pattern "
            "unknown to our reference bank — NEVER a confirmed new species. Zero candidates is an "
            "acceptable, scientifically honest outcome."
        ),
        "candidates": candidates,
        "rejected_unfamiliar_clusters": rejected_unknown,
    }
    (OUT_DIR / "candidate_investigation_records.json").write_text(json.dumps(cand_doc, indent=2), encoding="utf-8")

    metrics_out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": dt,
        "seed": SEED,
        "n_resamples": N_RESAMPLES,
        "cross_modal_links": 0,
        "audio": {
            "unseen_hdbscan_post_hoc": aud["post_hoc_metrics_hdbscan"],
            "unseen_agglomerative_post_hoc": aud["post_hoc_metrics_agglomerative"],
            "exploratory_full_300_post_hoc": aud["exploratory_full_manifest_300"],
            "cluster_verdict_counts": aud["cluster_verdict_counts"],
            "n_candidates": aud["n_candidate_clusters"],
        },
        "image": {
            "unseen_hdbscan_post_hoc": img["post_hoc_metrics_hdbscan"],
            "unseen_agglomerative_post_hoc": img["post_hoc_metrics_agglomerative"],
            "exploratory_full_1187_post_hoc": img["exploratory_full_manifest_1187"],
            "cluster_verdict_counts": img["cluster_verdict_counts"],
            "n_candidates": img["n_candidate_clusters"],
        },
    }
    (OUT_DIR / "metrics_and_evaluation.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    (OUT_DIR / "metrics_and_evaluation.md").write_text(
        "\n".join([
            "# ARANYA — Phase 4 Discovery Metrics & Evaluation",
            "",
            f"- **Runtime:** `{dt:.2f} s` | **Resamples:** `{N_RESAMPLES}` | **Seed:** `{SEED}` | **Cross-modal links:** `0`",
            "",
            "| Modality (Unseen Stream) | Clusters | Noise Share | Purity (non-noise) | NMI (all) | Candidates |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| Audio (`n=100`, WG BirdCLEF) | {aud['unseen_stream_primary_clustering']['n_clusters']} | {aud['post_hoc_metrics_hdbscan']['noise_share']} | {aud['post_hoc_metrics_hdbscan']['purity_non_noise']} | {aud['post_hoc_metrics_hdbscan']['nmi_all']} | **`{aud['n_candidate_clusters']}`** |",
            f"| Image (`n=394`, CCT20 US fauna) | {img['unseen_stream_primary_clustering']['n_clusters']} | {img['post_hoc_metrics_hdbscan']['noise_share']} | {img['post_hoc_metrics_hdbscan']['purity_non_noise']} | {img['post_hoc_metrics_hdbscan']['nmi_all']} | **`{img['n_candidate_clusters']}`** |",
            "",
            f"> Total `candidate_biological_pattern` clusters: **`{len(candidates)}`** (`{len(rejected_unknown)}` unfamiliar clusters inspected and rejected/held as ambiguous).",
            "",
            "**Note:** All purity/NMI scores are strictly post-hoc; dataset labels never entered clustering or verdict generation. CCT20 is US fauna, not Western Ghats.",
            "",
        ]),
        encoding="utf-8",
    )

    summary = {
        "generated_at_utc": metrics_out["generated_at_utc"],
        "runtime_sec": dt,
        "cross_modal_links": 0,
        "synthetic_excluded_audio": aud["n_synthetic_excluded"],
        "synthetic_excluded_image": img["n_synthetic_excluded"],
        "audio_n_clusters": aud["unseen_stream_primary_clustering"]["n_clusters"],
        "audio_n_candidates": aud["n_candidate_clusters"],
        "audio_verdict_counts": aud["cluster_verdict_counts"],
        "image_n_clusters": img["unseen_stream_primary_clustering"]["n_clusters"],
        "image_n_candidates": img["n_candidate_clusters"],
        "image_verdict_counts": img["cluster_verdict_counts"],
        "total_candidates": len(candidates),
    }
    (OUT_DIR / "phase4_execution_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Phase 4 Discovery Complete ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
