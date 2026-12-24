"""ARANYA Phase 6 Stage 2 — Ordered Six-Step Falsification Checks.

Applied in exact required order:
  1. Provenance validation
  2. Observation quality
  3. Detection status
  4. Reference-bank matcher reliability
  5. Geographic plausibility
  6. Evidence linkage status

Never accepts dataset species labels. Missing evidence stays `not_available`,
never `clean`. Geographic contradictions trigger review flags, NEVER automatic
verdict changes. Synthetic or untraceable observations are refused.
"""

from __future__ import annotations

from typing import Any

from src.falsification_engine.models import (
    STATUS_FAILED,
    STATUS_INCONCLUSIVE,
    STATUS_NOT_AVAILABLE,
    STATUS_PASSED,
    VERDICT_AMBIGUOUS,
    VERDICT_NOISE_OR_ARTEFACT,
)

VALID_ENTITY_PREFIXES: tuple[str, ...] = ("AUD:", "IMG:", "CROP:", "DET:", "CLUSTER:")

# Conservative bounding box for declared Western Ghats study region (screening flag only)
WG_LAT_MIN, WG_LAT_MAX = 7.0, 22.0
WG_LON_MIN, WG_LON_MAX = 72.0, 80.5

CHECK_ORDER: tuple[str, ...] = (
    "provenance_validation",
    "observation_quality",
    "detection_status",
    "reference_bank_matcher_reliability",
    "geographic_plausibility",
    "evidence_linkage_status",
)


def _make_check(
    order: int,
    name: str,
    status: str,
    flag: str,
    explanation: str,
    verdict_cap: str | None = None,
    review_flag: bool = False,
) -> dict[str, Any]:
    return {
        "check_order": order,
        "check_name": name,
        "status": status,
        "flag": flag,
        "review_flag": review_flag,
        "recommended_verdict_cap": verdict_cap,
        "explanation": explanation,
    }


def check_provenance(
    *,
    entity_id: str,
    source_dataset: str,
    source_ref: str,
    is_synthetic: bool,
) -> dict[str, Any]:
    """Check 1: Refuse synthetic or untraceable observations."""
    if is_synthetic is True:
        raise ValueError(f"Synthetic observation refused in real ledger: {entity_id}")
    if (
        not isinstance(entity_id, str)
        or not entity_id.strip().startswith(VALID_ENTITY_PREFIXES)
        or not source_dataset.strip()
        or not source_ref.strip()
    ):
        raise ValueError(f"Untraceable observation refused in real ledger: {entity_id!r}")
    return _make_check(
        1,
        "provenance_validation",
        STATUS_PASSED,
        "verified_real_traceable",
        f"Traceable real record from '{source_dataset}' ({source_ref}).",
    )


def check_quality(
    *,
    quality_status: str,
    quality_tier: str,
    quality_technical_status: str,
) -> dict[str, Any]:
    """Check 2: Confirmed corruption/artefact -> noise_or_artefact; poor -> ambiguous; missing -> not_available."""
    if quality_status != "available" or quality_tier == "not_available":
        return _make_check(
            2,
            "observation_quality",
            STATUS_NOT_AVAILABLE,
            "quality_not_available",
            "Observation quality metadata is unavailable; kept explicitly not_available (never assumed clean).",
        )
    if quality_technical_status == "corrupt_signal":
        return _make_check(
            2,
            "observation_quality",
            STATUS_FAILED,
            "audio_corrupt_signal_flat_or_empty",
            "Objective corrupt/empty/flat-noise signal confirmed by adaptive audio activity assessment.",
            verdict_cap=VERDICT_NOISE_OR_ARTEFACT,
        )
    if quality_technical_status == "confirmed_artefact":
        return _make_check(
            2,
            "observation_quality",
            STATUS_FAILED,
            "confirmed_artefact",
            "Objective clipping/recording artefact confirmed.",
            verdict_cap=VERDICT_NOISE_OR_ARTEFACT,
        )
    if quality_tier in {"poor", "unusable"} or quality_technical_status in {
        "low_quality_image",
        "obstructed_animal",
        "low_signal_quality",
    }:
        return _make_check(
            2,
            "observation_quality",
            STATUS_INCONCLUSIVE,
            "poor_or_obstructed_quality",
            f"Quality tier '{quality_tier}' ({quality_technical_status}); capped at ambiguous_insufficient_evidence.",
            verdict_cap=VERDICT_AMBIGUOUS,
            review_flag=True,
        )
    if quality_tier == "caution":
        return _make_check(
            2,
            "observation_quality",
            STATUS_INCONCLUSIVE,
            "quality_caution",
            "Usable signal with quality cautions noted for review.",
            review_flag=False,
        )
    return _make_check(
        2,
        "observation_quality",
        STATUS_PASSED,
        "quality_ok",
        f"Observation quality tier '{quality_tier}' passed screening.",
    )


def check_detection(*, modality: str, entity_type: str, technical_status: str) -> dict[str, Any]:
    """Check 3: Detector misses remain ambiguous_insufficient_evidence (never noise_or_artefact)."""
    if entity_type == "cluster":
        return _make_check(
            3,
            "detection_status",
            STATUS_PASSED,
            "cluster_level_record",
            "Cluster aggregates previously encoded observations; individual detector statuses tracked per member.",
        )
    if modality == "audio":
        return _make_check(
            3,
            "detection_status",
            STATUS_PASSED,
            "audio_not_camera_trap",
            "Audio stream does not use MegaDetector bounding-box detection.",
        )
    if technical_status in {"no_animal_detection", "detector_no_detection"}:
        return _make_check(
            3,
            "detection_status",
            STATUS_INCONCLUSIVE,
            "no_animal_detection",
            "MegaDetector found no animal crop; missing detection is not evidence of noise/artefact.",
            verdict_cap=VERDICT_AMBIGUOUS,
        )
    return _make_check(
        3,
        "detection_status",
        STATUS_PASSED,
        "animal_detected",
        "Animal crop detected and encoded.",
    )


def check_matcher_reliability(
    *,
    modality: str,
    bank_status: str,
    original_verdict: str,
    possible_match: str,
) -> dict[str, Any]:
    """Check 4: Image matched_known_bank -> ambiguous (reference_match_unconfirmed); audio untouched."""
    if modality == "image" and (bank_status == "matched_known_bank" or original_verdict == "known_species"):
        label_note = f" Possible match '{possible_match}' displayed separately (unconfirmed)." if possible_match else ""
        return _make_check(
            4,
            "reference_bank_matcher_reliability",
            STATUS_INCONCLUSIVE,
            "reference_match_unconfirmed",
            f"Image BioCLIP 2 matcher reliability is insufficient for confirmed identification.{label_note}",
            verdict_cap=VERDICT_AMBIGUOUS,
            review_flag=True,
        )
    if bank_status == "detector_no_detection":
        return _make_check(
            4,
            "reference_bank_matcher_reliability",
            STATUS_NOT_AVAILABLE,
            "matcher_skipped_no_crop",
            "No animal crop available for reference-bank matching.",
        )
    if bank_status == "unknown_to_bank":
        return _make_check(
            4,
            "reference_bank_matcher_reliability",
            STATUS_INCONCLUSIVE,
            "unknown_to_bank",
            "Observation below frozen reference-bank acceptance threshold; unknown to our bank is NOT a confirmed new species.",
            verdict_cap=VERDICT_AMBIGUOUS,
        )
    if modality == "audio" and bank_status == "matched_known_bank":
        return _make_check(
            4,
            "reference_bank_matcher_reliability",
            STATUS_PASSED,
            "audio_reference_bank_match",
            "Audio matched frozen BirdNET v2.4 Western Ghats reference bank (image-specific downgrade NOT applied).",
        )
    return _make_check(
        4,
        "reference_bank_matcher_reliability",
        STATUS_INCONCLUSIVE,
        "cluster_or_unconfirmed",
        "Cluster-level or unconfirmed bank status retained conservatively.",
    )


def check_geographic_plausibility(
    *,
    modality: str,
    fauna_region: str,
    latitude: float | None,
    longitude: float | None,
    expected_region: str = "Western Ghats, India",
) -> dict[str, Any]:
    """Check 5: Geographic contradictions raise review_flag ONLY (never automatic verdict change)."""
    if modality == "image":
        if "NOT Western Ghats" in fauna_region or ("US_" in fauna_region and "Western Ghats" in expected_region):
            return _make_check(
                5,
                "geographic_plausibility",
                STATUS_INCONCLUSIVE,
                "geo_region_mismatch_review_only",
                f"Dataset fauna region '{fauna_region}' differs from target region '{expected_region}'. Flagged for review only; verdict unchanged.",
                verdict_cap=None,
                review_flag=True,
            )
        if latitude is None or longitude is None:
            return _make_check(
                5,
                "geographic_plausibility",
                STATUS_NOT_AVAILABLE,
                "geo_coordinates_missing",
                "GPS coordinates unavailable; cannot confirm geographic plausibility.",
            )
    if latitude is None or longitude is None:
        return _make_check(
            5,
            "geographic_plausibility",
            STATUS_NOT_AVAILABLE,
            "geo_coordinates_missing",
            "GPS coordinates unavailable; missing metadata does not penalise observation.",
        )
    in_wg = (WG_LAT_MIN <= latitude <= WG_LAT_MAX) and (WG_LON_MIN <= longitude <= WG_LON_MAX)
    if not in_wg:
        return _make_check(
            5,
            "geographic_plausibility",
            STATUS_INCONCLUSIVE,
            "geo_outside_expected_region_review_only",
            f"Coordinates ({latitude:.4f}, {longitude:.4f}) fall outside declared Western Ghats box; review flag only, verdict unchanged.",
            verdict_cap=None,
            review_flag=True,
        )
    return _make_check(
        5,
        "geographic_plausibility",
        STATUS_PASSED,
        "geo_within_declared_region",
        f"Coordinates ({latitude:.4f}, {longitude:.4f}) lie within declared Western Ghats study box.",
    )


def check_evidence_linkage(*, link_status: str) -> dict[str, Any]:
    """Check 6: Confirm independent datasets remain unlinked (no fabricated corroboration)."""
    if link_status != "unlinked_independent_dataset":
        return _make_check(
            6,
            "evidence_linkage_status",
            STATUS_INCONCLUSIVE,
            "non_default_link_requires_review",
            f"Link status '{link_status}' must be backed by verified event, time, and location evidence.",
            review_flag=True,
        )
    return _make_check(
        6,
        "evidence_linkage_status",
        STATUS_NOT_AVAILABLE,
        "unlinked_independent_dataset",
        "Audio (BirdCLEF 2024) and image (CCT20) datasets are independent; no cross-modal link created.",
    )


def run_six_checks(
    *,
    entity_id: str,
    entity_type: str,
    modality: str,
    source_dataset: str,
    source_ref: str,
    is_synthetic: bool,
    quality_status: str,
    quality_tier: str,
    quality_technical_status: str,
    technical_status: str,
    bank_status: str,
    original_verdict: str,
    possible_match: str,
    fauna_region: str,
    latitude: float | None,
    longitude: float | None,
    link_status: str,
) -> list[dict[str, Any]]:
    """Run all 6 checks strictly in canonical order."""
    checks = [
        check_provenance(
            entity_id=entity_id,
            source_dataset=source_dataset,
            source_ref=source_ref,
            is_synthetic=is_synthetic,
        ),
        check_quality(
            quality_status=quality_status,
            quality_tier=quality_tier,
            quality_technical_status=quality_technical_status,
        ),
        check_detection(
            modality=modality,
            entity_type=entity_type,
            technical_status=technical_status,
        ),
        check_matcher_reliability(
            modality=modality,
            bank_status=bank_status,
            original_verdict=original_verdict,
            possible_match=possible_match,
        ),
        check_geographic_plausibility(
            modality=modality,
            fauna_region=fauna_region,
            latitude=latitude,
            longitude=longitude,
        ),
        check_evidence_linkage(link_status=link_status),
    ]
    assert tuple(c["check_name"] for c in checks) == CHECK_ORDER
    return checks
