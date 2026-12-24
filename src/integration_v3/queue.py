"""ARANYA Phase 6 Stage 2 — Deterministic Prioritised Investigation Queue."""

from __future__ import annotations

from typing import Any

from src.falsification_engine.models import (
    VERDICT_AMBIGUOUS,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_NOISE_OR_ARTEFACT,
)

_PRIORITY_LABELS = {
    1: "critical",
    2: "high",
    3: "medium",
    4: "low",
}


def build_investigation_queue(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce deterministic, sorted investigation queue without inventing scores."""
    items: list[dict[str, Any]] = []
    for r in records:
        verdict = r["final_verdict"]
        etype = r["entity_type"]
        modality = r["modality"]
        review_flags = list(r.get("review_flags", []))
        failed_gates = list(r.get("failed_gates", []))

        # Priority assignment (transparent rule-based, zero fabricated numeric scores)
        if verdict == VERDICT_CANDIDATE_PATTERN:
            rank = 1
            reason = "candidate_biological_pattern_requires_expert_review"
            action = "Inspect all supporting/contradicting evidence and obtain independent verification."
        elif etype == "cluster" and (r.get("score_value") is not None and float(r["score_value"]) >= 0.50):
            rank = 1
            reason = "cluster_high_unknown_to_bank_fraction"
            action = f"Review cluster membership, failed gates ({';'.join(failed_gates)}), and artefact flags."
        elif any(f.startswith("geo_outside_") for f in review_flags):
            rank = 1
            reason = "geographic_contradiction_review_flag"
            action = "Verify recording coordinates and metadata provenance; do not auto-reject."
        elif etype == "cluster" and r.get("verdict_changed"):
            rank = 2
            reason = "image_cluster_reference_match_unconfirmed"
            action = "Verify cluster member identities manually; possible matches are unconfirmed."
        elif modality == "audio" and r.get("bank_status") == "unknown_to_bank" and verdict == VERDICT_AMBIGUOUS:
            rank = 2
            reason = "audio_unknown_to_bank_usable_signal"
            action = "Inspect spectrogram, check independent recordings, and compare against expanded reference calls."
        elif modality == "image" and r.get("quality_tier") in {"poor", "unusable"}:
            rank = 2
            reason = "image_poor_quality_or_obstructed"
            action = "Inspect raw frame manually; poor quality limits automated matching."
        elif verdict == VERDICT_AMBIGUOUS:
            rank = 3
            reason = ";".join(r.get("change_reasons", [])) or r.get("bank_status", "ambiguous")
            if r.get("technical_status") == "no_animal_detection":
                action = "Inspect raw camera-trap frame to distinguish detector miss from empty trigger."
            elif r.get("possible_match"):
                action = "Review possible_match (unconfirmed) and seek verified species-level metadata."
            else:
                action = "Gather additional independent evidence before updating verdict."
        elif verdict == VERDICT_NOISE_OR_ARTEFACT:
            rank = 4
            reason = ";".join(r.get("change_reasons", [])) or "confirmed_noise_or_artefact"
            action = "Retain in artefact log; no biological escalation unless contradicted."
        else:
            rank = 4
            reason = "audio_known_reference_match"
            action = "Routine audit sampling only."

        items.append(
            {
                "priority_rank": rank,
                "priority_label": _PRIORITY_LABELS[rank],
                "entity_id": r["entity_id"],
                "entity_type": etype,
                "modality": modality,
                "final_verdict": verdict,
                "possible_match": r.get("possible_match", ""),
                "primary_reason": reason,
                "review_flags": ";".join(review_flags),
                "quality_status": r.get("quality_status", "not_available"),
                "failed_gates": ";".join(failed_gates),
                "recommended_next_action": action,
                "link_status": r.get("link_status", "unlinked_independent_dataset"),
            }
        )

    items.sort(key=lambda x: (x["priority_rank"], x["modality"], x["entity_type"], x["entity_id"]))
    return items
