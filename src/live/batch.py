"""Group a batch of unfamiliar observations, using the project's frozen Phase 4 method.

HDBSCAN (min_cluster_size=3, min_samples=2, cosine) and 25-run resampling stability
come from src.discovery_v3. A cluster is only "worth expert review" if the existing
verdict rule agrees: unknown to the bank, stable, and seen in >= 2 independent
recording sessions. Sessions are declared by the user; file count is never enough.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.discovery_v3.clustering import compute_resampling_stability, run_hdbscan_cosine
from src.falsification_engine.open_set_v2 import (
    LabelFreeObservationInput,
    generate_label_free_verdict,
    score_queries_label_free,
)
from src.live import engine

MIN_BATCH = 4  # the stability test cannot resample fewer than four observations
RECOMMENDED_PER_PATTERN = 5  # empirical Stage 2 check: 4+4 formed 0 HDBSCAN clusters; 5+5 formed 2
RECOMMENDED_TOTAL = 10
SAME_RECORDING_SIMILARITY = 0.9995


def _similarity_diagnostics(vectors: np.ndarray) -> dict[str, Any]:
    """Summarize off-diagonal pairwise cosine similarities without altering clustering."""
    n = int(vectors.shape[0])
    if n < 2:
        return {"pairs": 0, "min": None, "median": None, "mean": None, "max": None,
                "pairs_above_065": 0, "pairs_above_075": 0}
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    tri = sim[np.triu_indices(n, k=1)]
    return {
        "pairs": int(tri.size),
        "min": round(float(np.min(tri)), 3),
        "median": round(float(np.median(tri)), 3),
        "mean": round(float(np.mean(tri)), 3),
        "max": round(float(np.max(tri)), 3),
        "pairs_above_065": int(np.sum(tri >= 0.65)),
        "pairs_above_075": int(np.sum(tri >= 0.75)),
    }


def _explain_no_clusters(n_items: int, modality: str, diag: dict[str, Any]) -> str:
    label = "recordings" if modality == "audio" else "image crops"
    reasons = [f"HDBSCAN (min_cluster_size=3, min_samples=2, cosine) found no dense {modality} group among {n_items} unfamiliar {label}."]
    if n_items < RECOMMENDED_TOTAL:
        reasons.append(
            f"Only {n_items} unfamiliar {modality} items were eligible (minimum is {MIN_BATCH} to run resampling, "
            f"but Stage 2 tests needed ~{RECOMMENDED_PER_PATTERN} per distinct pattern / {RECOMMENDED_TOTAL} total for 2 clusters)."
        )
    if diag["pairs_above_065"] == 0 and diag["pairs"] > 0:
        reasons.append("No pair reached cosine similarity 0.65 — submissions look too acoustically/visually dissimilar to group.")
    elif diag["max"] is not None and diag["median"] is not None and diag["max"] - diag["median"] < 0.12:
        reasons.append("Pairwise similarities are nearly uniform; HDBSCAN needs at least two distinct dense neighbourhoods to separate patterns.")
    reasons.append("Thresholds are intentionally NOT relaxed to force clusters.")
    return " ".join(reasons)


def _eligible(result: dict[str, Any]) -> str:
    """Return '' if usable for discovery, otherwise the reason it was left out."""
    if result.get("_vector") is None:
        return "no usable fingerprint (rejected or model unavailable)"
    if result["reference_match"]["inside_bank"]:
        return "matches the reference bank"
    if result["quality"]["technical_status"] != "ok":
        return "signal quality too low"
    return ""


def cluster_batch(items: list[tuple[dict[str, Any], str]]) -> dict[str, Any]:
    """items: (live result, declared session label) pairs."""
    report: dict[str, Any] = {
        "groups": [],
        "excluded": [],
        "diagnostics": {
            "min_batch": MIN_BATCH,
            "recommended_per_pattern": RECOMMENDED_PER_PATTERN,
            "recommended_total": RECOMMENDED_TOTAL,
            "by_modality": {},
        },
        "notes": [
            "Session labels are your declaration; ARANYA cannot verify that recordings are independent.",
            "A group is a similarity pattern, not a species. Similarity clustering never establishes unfamiliar biology or species discovery.",
            "Audio and image observations are always grouped separately (never linked across modalities).",
        ],
    }
    by_modality: dict[str, list[tuple[dict[str, Any], str]]] = {}
    seen: set[str] = set()
    for result, session in items:
        why = _eligible(result)
        if result["id"] in seen:
            why = "same file submitted twice"
        elif not why and any(float(np.dot(result["_vector"], other["_vector"])) >= SAME_RECORDING_SIMILARITY
                             for other, _ in by_modality.get(result["modality"], [])):
            why = "near-identical copy of another submission"
        seen.add(result["id"])
        if why:
            report["excluded"].append({"filename": result["filename"], "reason": why})
        else:
            by_modality.setdefault(result["modality"], []).append((result, session.strip().lower()))

    for modality, members in by_modality.items():  # audio and images are never mixed
        vectors = np.stack([r["_vector"] for r, _ in members])
        sim_diag = _similarity_diagnostics(vectors)
        mod_diag: dict[str, Any] = {
            "eligible": len(members),
            "similarity": sim_diag,
            "n_clusters": 0,
            "n_noise": len(members),
            "why_no_clusters": None,
        }
        report["diagnostics"]["by_modality"][modality] = mod_diag
        if len(members) < MIN_BATCH:
            mod_diag["why_no_clusters"] = (
                f"{len(members)} unfamiliar {modality} item(s) eligible: at least {MIN_BATCH} are needed to run "
                f"resampling stability, and ~{RECOMMENDED_PER_PATTERN} per pattern ({RECOMMENDED_TOTAL} total) are recommended."
            )
            report["notes"].append(mod_diag["why_no_clusters"])
            continue
        clusters = run_hdbscan_cosine(vectors, min_cluster_size=3, min_samples=2)
        mod_diag["n_clusters"] = int(clusters.n_clusters)
        mod_diag["n_noise"] = int(clusters.n_noise)
        stability = compute_resampling_stability(vectors, clusters)["per_cluster"]
        score_name, threshold = engine._threshold(modality)
        scores = score_queries_label_free(vectors, engine._bank(modality))
        for label in sorted(set(clusters.labels.tolist()) - {-1}):
            idx = np.where(clusters.labels == label)[0]
            sessions = {members[i][1] for i in idx if members[i][1]}
            stable = bool(stability[str(label)]["is_stable"])
            verdicts = [generate_label_free_verdict(
                LabelFreeObservationInput(
                    observation_id=members[i][0]["id"], modality=modality, signal_usable=True,
                    technical_status="ok", has_embedding=True,
                    independent_repeat_count=max(1, len(sessions)), cluster_stable=stable),
                scores[i], score_name, threshold).primary_verdict for i in idx]
            candidate = all(v == "candidate_biological_pattern" for v in verdicts)
            against = []
            if not stable:
                against.append("The group does not survive resampling.")
            if len(sessions) < 2:
                against.append("Fewer than two independent recording sessions were declared.")
            report["groups"].append({
                "modality": modality, "files": [members[i][0]["filename"] for i in idx], "sessions": len(sessions),
                "stable": stable, "persistence": stability[str(label)]["persistence_jaccard_mean"],
                "similarity": round(clusters.cluster_mean_cosine_sim[int(label)], 3),
                "verdict": "candidate_biological_pattern" if candidate else "ambiguous_insufficient_evidence",
                "against": against,
            })
        noise = [members[i][0]["filename"] for i in np.where(clusters.labels == -1)[0]]
        if noise:
            report["notes"].append(f"Not grouped with anything ({modality}): {', '.join(noise)}. Not grouped does not mean new.")
        if not clusters.n_clusters:
            why = _explain_no_clusters(len(members), modality, sim_diag)
            mod_diag["why_no_clusters"] = why
            report["notes"].append(why)
    return report
