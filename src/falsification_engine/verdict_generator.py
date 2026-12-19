"""Verdict Generator and Prioritized Investigation Queue for ARANYA.

Strictly enforces:
- Exactly four primary verdicts:
    known_species | noise_or_artefact | candidate_biological_pattern | ambiguous_insufficient_evidence
- Zero manufactured numerical confidence scores.
- Never declares any observation a confirmed new species.
- Missing evidence (`not_available`) never causes a biological hypothesis to fail.
"""

from __future__ import annotations

from .models import (
    STATUS_FAILED,
    STATUS_INCONCLUSIVE,
    STATUS_NOT_AVAILABLE,
    STATUS_PASSED,
    VERDICT_AMBIGUOUS,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
    EvidenceRecord,
    FalsificationTestResult,
    InvestigationItem,
    VerdictRecord,
)


def _tests_by_name(tests: list[FalsificationTestResult]) -> dict[str, FalsificationTestResult]:
    return {t.test_name: t for t in tests}


def _collect_ledger(
    record: EvidenceRecord, tests: list[FalsificationTestResult]
) -> tuple[list[str], list[str]]:
    """Build transparent supporting vs contradicting evidence lists for the ledger."""
    supporting: list[str] = []
    contradicting: list[str] = []

    tmap = _tests_by_name(tests)
    sq = tmap["signal_quality"]
    ks = tmap["known_species"]
    na = tmap["noise_and_artefact"]
    rep = tmap["repeatability"]
    cs = tmap["cluster_stability"]

    if record.modality == "audio":
        mp = record.model_predictions
        emb = record.embedding_evidence
        dur = record.quality_evidence.get("duration_sec")
        conf = mp.get("confidence")
        pred = mp.get("predicted_common_name")
        ds = record.dataset_context.get("dataset_common_name")
        nn_sim = emb.get("nearest_neighbor_similarity")
        cid = record.clustering_and_stability.get("cluster_id")

        if sq.status == STATUS_PASSED:
            supporting.append(f"Audio passed technical usability check ({dur:.2f}s)." if dur is not None else "Audio passed technical usability check.")
        elif sq.status == STATUS_INCONCLUSIVE:
            contradicting.append(sq.explanation)
        elif sq.status == STATUS_FAILED:
            contradicting.append(sq.explanation)

        if ks.status == STATUS_PASSED:
            supporting.append(f"BirdNET matched dataset label '{ds}' as '{pred}' (raw model conf={conf:.4f}).")
        elif mp.get("matches_dataset_label") is False and pred:
            contradicting.append(f"BirdNET predicted '{pred}' (conf={conf:.4f}), disagreeing with dataset label '{ds}'.")
        elif mp.get("processing_status") == "no_detection_above_threshold":
            contradicting.append("No BirdNET detection exceeded threshold (0.05); short clip or coverage gap possible.")

        if na.status == STATUS_PASSED:
            supporting.append("No technical clipping, silence, or duration artefacts detected.")
        elif na.status in {STATUS_FAILED, STATUS_INCONCLUSIVE}:
            contradicting.append(na.explanation)

        if cs.status == STATUS_PASSED:
            supporting.append(f"Stable HDBSCAN cluster membership (cluster={cid}).")
        elif cs.status == STATUS_INCONCLUSIVE and cid == -1:
            contradicting.append(f"HDBSCAN outlier (-1, nearest-neighbor cosine sim={nn_sim}). Note: outlier ≠ unknown species.")
        elif cs.status == STATUS_FAILED:
            contradicting.append(cs.explanation)

        if rep.status == STATUS_NOT_AVAILABLE:
            contradicting.append("Independent repeatability untested (only 1 recording per species in current sample).")

    else:
        q = record.quality_evidence
        cat = q.get("image_detection_category")
        conf = q.get("image_detection_confidence")
        ds = record.dataset_context.get("dataset_label")

        if sq.status == STATUS_PASSED:
            supporting.append(f"Strong MegaDetector detection ('{cat}', conf={conf:.4f}) with valid bounding box.")
        elif sq.status == STATUS_INCONCLUSIVE:
            contradicting.append(sq.explanation)
        elif sq.status == STATUS_FAILED:
            contradicting.append(sq.explanation)

        if na.status == STATUS_PASSED:
            supporting.append(f"Biological object detected ('{cat}') with no non-wildlife artefact flag.")
        elif na.status in {STATUS_FAILED, STATUS_INCONCLUSIVE}:
            contradicting.append(na.explanation)

        if record.embedding_evidence.get("embedding_model"):
            nn_sim = record.embedding_evidence.get("nearest_neighbor_similarity")
            supporting.append(f"BioCLIP embeddings attached (nearest-neighbor cosine sim={nn_sim}).")
        elif cat == "animal":
            contradicting.append("BioCLIP 2 embeddings are pending (Person 3); species-level identity cannot be assessed.")

        if ds == "empty" and cat == "animal":
            supporting.append(f"MegaDetector flagged a potential animal (conf={conf:.4f}) missed by the 'empty' label.")
        elif ds not in {None, "empty", "car"} and cat == "empty":
            contradicting.append(f"Dataset label '{ds}' conflicts with MegaDetector 'empty'/'no_detection' result.")

    return supporting, contradicting


def generate_verdict(
    record: EvidenceRecord,
    tests: list[FalsificationTestResult],
) -> VerdictRecord:
    """Apply transparent, falsification-first rules to produce one of 4 verdicts."""
    tmap = _tests_by_name(tests)
    sq = tmap["signal_quality"]
    ks = tmap["known_species"]
    na = tmap["noise_and_artefact"]
    rep = tmap["repeatability"]
    cs = tmap["cluster_stability"]

    tests_completed = [t.test_name for t in tests if t.status != STATUS_NOT_AVAILABLE]
    tests_unavailable = [t.test_name for t in tests if t.status == STATUS_NOT_AVAILABLE]
    supporting, contradicting = _collect_ledger(record, tests)

    # Gate 1: Non-biological / confirmed artefact / unreadable signal
    if record.modality == "audio" and sq.status == STATUS_FAILED:
        verdict = VERDICT_NOISE_OR_ARTEFACT
        explanation = "Audio failed technical usability checks; signal cannot be treated as biological discovery evidence."
        next_step = "Inspect raw recording integrity or replace with a usable recording."
        priority_hint = "low"
    elif record.modality == "audio" and na.status == STATUS_FAILED:
        verdict = VERDICT_NOISE_OR_ARTEFACT
        explanation = "Audio exhibits major recording artefacts (clipping/silence/unusable signal)."
        next_step = "Review waveform/spectrogram and discard or re-sample if corrupted."
        priority_hint = "low"
    elif record.modality == "image" and na.status == STATUS_FAILED:
        cat = record.quality_evidence.get("image_detection_category")
        verdict = VERDICT_NOISE_OR_ARTEFACT
        explanation = (
            f"Camera-trap frame is explained by a non-wildlife or confirmed empty trigger (category='{cat}')."
        )
        next_step = "Archive as non-target trigger; no species investigation required unless spot-checking detector errors."
        priority_hint = "low"
    elif record.modality == "image" and sq.status == STATUS_FAILED and record.dataset_context.get("dataset_label") in {"empty", "car"}:
        verdict = VERDICT_NOISE_OR_ARTEFACT
        explanation = "Failed/empty image detection aligns with non-wildlife/empty dataset context."
        next_step = "Archive as non-target frame."
        priority_hint = "low"

    # Gate 2: Strong known-species explanation (even if HDBSCAN outlier!)
    elif ks.status == STATUS_PASSED and na.status != STATUS_FAILED and sq.status != STATUS_FAILED:
        verdict = VERDICT_KNOWN_SPECIES
        if record.modality == "audio":
            pred = record.model_predictions.get("predicted_common_name")
            conf = record.model_predictions.get("confidence")
            outlier_note = (
                " Despite being an HDBSCAN outlier (expected with 1 recording/species), strong BirdNET agreement explains it."
                if record.clustering_and_stability.get("is_outlier") is True
                else ""
            )
            explanation = (
                f"Well explained by known species '{pred}' (BirdNET conf={conf:.4f}, matches dataset label).{outlier_note}"
            )
            next_step = "No escalation required; retain as known-species reference observation."
        else:
            pred = record.model_predictions.get("predicted_common_name")
            conf = record.model_predictions.get("confidence")
            explanation = f"BioCLIP prediction '{pred}' (conf={conf:.4f}) supports a known species."
            next_step = "Retain as known-species reference crop."
        priority_hint = "low"

    # Gate 3: Candidate biological pattern — ONLY after surviving all falsification gates
    elif (
        sq.status == STATUS_PASSED
        and na.status == STATUS_PASSED
        and ks.status == STATUS_FAILED
        and rep.status == STATUS_PASSED
        and cs.status == STATUS_PASSED
        and not record.validation_issues
    ):
        verdict = VERDICT_CANDIDATE_PATTERN
        explanation = (
            "A repeatable, cluster-stable, technically usable biological signal remains unexplained by known-species checks. "
            "This is a candidate biological pattern for expert review — NOT a confirmed new species."
        )
        next_step = "Escalate to taxonomic/field specialists with original media, embeddings, and independent sightings."
        priority_hint = "critical"

    # Gate 4: Ambiguous / insufficient evidence (safe default; never fails missing evidence)
    else:
        verdict = VERDICT_AMBIGUOUS
        if record.modality == "audio":
            mp = record.model_predictions
            if mp.get("processing_status") == "no_detection_above_threshold":
                explanation = (
                    "No BirdNET detection above threshold (0.05) on a short recording, with repeatability untested. "
                    "Insufficient evidence to classify as known species or candidate pattern."
                )
                next_step = "Listen to clip, lower detection threshold cautiously, and gather additional recordings of this species."
                priority_hint = "high"
            elif mp.get("matches_dataset_label") is False and mp.get("predicted_common_name"):
                explanation = (
                    f"Contradiction between BirdNET prediction ('{mp.get('predicted_common_name')}', conf={mp.get('confidence'):.4f}) "
                    f"and dataset label ('{record.dataset_context.get('dataset_common_name')}'). "
                    "Check for overlapping background species or model confusion before escalating."
                )
                next_step = "Inspect segment-level BirdNET timeline (birdnet_segments.csv) and spectrogram; obtain extra recordings."
                priority_hint = "high"
            else:
                explanation = (
                    "Available audio evidence is insufficient or contradictory to reach a reliable verdict."
                )
                next_step = "Collect additional independent recordings and review model outputs manually."
                priority_hint = "medium"
        else:
            q = record.quality_evidence
            cat = q.get("image_detection_category")
            conf = q.get("image_detection_confidence")
            ds = record.dataset_context.get("dataset_label")
            if cat == "empty" and ds not in {None, "empty", "car"}:
                explanation = (
                    f"MegaDetector returned 'no_detection' on an image labeled '{ds}'. "
                    "Possible missed animal due to lighting, distance, or threshold (conf=0.20)."
                )
                next_step = "Visually inspect original image and consider testing MegaDetector at conf=0.10."
                priority_hint = "high"
            elif cat == "animal" and ds == "empty":
                explanation = (
                    f"MegaDetector detected an 'animal' (conf={conf:.4f}) in an image labeled 'empty'. "
                    "Requires visual verification to separate a false positive from a missed animal."
                )
                next_step = "Inspect crop visually and run BioCLIP 2 once available."
                priority_hint = "high"
            elif cat == "animal" and conf is not None and conf < 0.40:
                explanation = (
                    f"Low-confidence animal detection (conf={conf:.4f}); BioCLIP 2 embeddings pending (Person 3)."
                )
                next_step = "Visually verify crop before downstream BioCLIP 2 similarity analysis."
                priority_hint = "medium"
            elif cat == "animal" and record.embedding_evidence.get("embedding_model") is None:
                explanation = (
                    f"Animal detected reliably (MegaDetector conf={conf:.4f}), but BioCLIP 2 species/embedding evidence is not yet available."
                )
                next_step = "Await Person 3 BioCLIP 2 embeddings to compare against known visual taxa."
                priority_hint = "medium"
            else:
                explanation = "Available image evidence is incomplete or contradictory."
                next_step = "Inspect image metadata and detector output manually."
                priority_hint = "medium"

    # Surface critical validation issues if present (never hide bad inputs)
    if record.validation_issues and verdict == VERDICT_KNOWN_SPECIES:
        verdict = VERDICT_AMBIGUOUS
        explanation += f" Downgraded due to validation issues: {', '.join(record.validation_issues)}."
        next_step = "Resolve data validation errors before trusting this verdict."
        priority_hint = "high"

    return VerdictRecord(
        observation_id=record.observation_id,
        modality=record.modality,
        source_filename=record.source_filename,
        primary_verdict=verdict,
        supporting_evidence=supporting,
        contradicting_evidence=contradicting,
        tests_completed=tests_completed,
        tests_unavailable=tests_unavailable,
        test_results=tests,
        explanation=explanation,
        recommended_next_investigation=next_step,
        missing_evidence=list(record.missing_or_insufficient_evidence),
        dataset_label=record.dataset_context.get("dataset_common_name")
        or record.dataset_context.get("dataset_label"),
        preliminary_priority_hint=priority_hint,
        linked_observation_ids=list(record.linked_observation_ids),
        link_status=record.link_status,
        source_trace=dict(record.source_trace),
    )


def build_investigation_queue(verdicts: list[VerdictRecord]) -> list[InvestigationItem]:
    """Rank observations prioritizing unresolved biological contradictions & meaningful signals."""
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

    items: list[InvestigationItem] = []
    for v in verdicts:
        if v.primary_verdict == VERDICT_CANDIDATE_PATTERN:
            prio = "critical"
        elif v.preliminary_priority_hint in priority_order:
            prio = v.preliminary_priority_hint
        elif v.primary_verdict == VERDICT_AMBIGUOUS:
            prio = "medium"
        else:
            prio = "low"

        items.append(
            InvestigationItem(
                priority_rank=0,  # filled after sorting
                investigation_priority=prio,
                observation_id=v.observation_id,
                modality=v.modality,
                source_filename=v.source_filename,
                dataset_label=v.dataset_label,
                preliminary_verdict=v.primary_verdict,
                main_reason=v.explanation,
                missing_evidence=list(v.missing_evidence),
                recommended_next_action=v.recommended_next_investigation,
                supporting_count=len(v.supporting_evidence),
                contradicting_count=len(v.contradicting_evidence),
                tests_completed_count=len(v.tests_completed),
                tests_unavailable_count=len(v.tests_unavailable),
            )
        )

    # Sort: priority tier -> ambiguous before known/noise -> more contradicting evidence -> ID
    verdict_order = {
        VERDICT_CANDIDATE_PATTERN: 0,
        VERDICT_AMBIGUOUS: 1,
        VERDICT_KNOWN_SPECIES: 2,
        VERDICT_NOISE_OR_ARTEFACT: 3,
    }
    items.sort(
        key=lambda x: (
            priority_order.get(x.investigation_priority, 9),
            verdict_order.get(x.preliminary_verdict, 9),
            -x.contradicting_count,
            x.observation_id,
        )
    )
    for rank, item in enumerate(items, start=1):
        item.priority_rank = rank
    return items
