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
SAME_RECORDING_SIMILARITY = 0.9995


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
    report: dict[str, Any] = {"groups": [], "excluded": [], "notes": [
        "Session labels are your declaration; ARANYA cannot verify that recordings are independent.",
        "A group is a similarity pattern, not a species.",
    ]}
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
        if len(members) < MIN_BATCH:
            report["notes"].append(f"{len(members)} unfamiliar {modality} item(s): at least {MIN_BATCH} are needed to group them.")
            continue
        vectors = np.stack([r["_vector"] for r, _ in members])
        clusters = run_hdbscan_cosine(vectors, min_cluster_size=3, min_samples=2)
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
            report["notes"].append(f"Not grouped with anything: {', '.join(noise)}. Not grouped does not mean new.")
        if not clusters.n_clusters:
            report["notes"].append("No groups formed. This method needs at least two different kinds of sound in a batch to separate them.")
    return report
