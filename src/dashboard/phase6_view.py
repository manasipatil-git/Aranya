"""ARANYA Phase 6 Stage 4 — Read-Only Unified Evidence View (Section 10 · Primary).

Reads strictly from:
  - outputs/v3/p6/stage2/ (records.json, verdicts.csv, changes.csv, candidate_queue.csv, input_hashes.json)
  - outputs/v3/p6/stage3/ (linkage_summary.json, linkage_relationships.csv)

Never modifies protected outputs, never runs model inference, never fabricates data
when files are missing, never promotes verdicts, and never includes synthetic fixtures
in real-data counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

VERDICT_LABELS = {
    "known_species": "Known species",
    "noise_or_artefact": "Noise / artefact",
    "candidate_biological_pattern": "Candidate biological pattern",
    "ambiguous_insufficient_evidence": "Ambiguous / insufficient evidence",
}
VERDICT_COLORS = {
    "known_species": "#1f7a4c",
    "noise_or_artefact": "#6b7280",
    "candidate_biological_pattern": "#b45309",
    "ambiguous_insufficient_evidence": "#2563eb",
}
LEGACY_WARNING_TEXT = "Legacy baseline — dataset-label-dependent; not the current scientific verdict."


def load_phase6_data(project_root: Path) -> dict[str, Any]:
    """Load Stage 2 & Stage 3 outputs strictly read-only; report missing files cleanly."""
    s2_dir = project_root / "outputs" / "v3" / "p6" / "stage2"
    s3_dir = project_root / "outputs" / "v3" / "p6" / "stage3"

    required_s2 = ("records.json", "verdicts.csv", "changes.csv", "candidate_queue.csv")
    required_s3 = ("linkage_summary.json", "linkage_relationships.csv")
    missing = [
        f"outputs/v3/p6/stage2/{fn}" for fn in required_s2 if not (s2_dir / fn).is_file()
    ] + [
        f"outputs/v3/p6/stage3/{fn}" for fn in required_s3 if not (s3_dir / fn).is_file()
    ]
    if missing:
        return {"available": False, "missing_files": missing}

    records_payload = json.loads((s2_dir / "records.json").read_text(encoding="utf-8"))
    verdicts_df = pd.read_csv(s2_dir / "verdicts.csv")
    changes_df = pd.read_csv(s2_dir / "changes.csv")
    queue_df = pd.read_csv(s2_dir / "candidate_queue.csv")
    linkage_summary = json.loads((s3_dir / "linkage_summary.json").read_text(encoding="utf-8"))
    linkage_df = pd.read_csv(s3_dir / "linkage_relationships.csv")

    # Safeguard: ensure synthetic records never enter dashboard real-data counts
    real_verdicts = verdicts_df[verdicts_df["is_synthetic"] == False].copy()  # noqa: E712
    real_linkage = linkage_df[linkage_df["is_synthetic"] == False].copy()  # noqa: E712
    synthetic_excluded = int((verdicts_df["is_synthetic"] == True).sum())  # noqa: E712

    return {
        "available": True,
        "missing_files": [],
        "records_payload": records_payload,
        "verdicts_df": real_verdicts,
        "changes_df": changes_df,
        "queue_df": queue_df,
        "linkage_summary": linkage_summary,
        "linkage_df": real_linkage,
        "synthetic_excluded": synthetic_excluded,
    }


def _metric_card(label: str, value: str | int, sub: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def render_phase6_section10(p6: dict[str, Any]) -> None:
    """Render Section 10 — Phase 6 Unified Evidence (Primary Scientific View)."""
    st.markdown(
        """
        <div class="aranya-banner">
          <h1>10. Phase 6 — Unified Evidence View (Primary)</h1>
          <p>Authoritative conservative verdicts from Stage 2 · Strict Stage 3 linkage · Read-only</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not p6.get("available"):
        st.warning(
            "Phase 6 Stage 2/3 evidence files are missing — no data has been fabricated. "
            "Missing files: " + ", ".join(f"`{m}`" for m in p6.get("missing_files", []))
        )
        return

    v_df: pd.DataFrame = p6["verdicts_df"]
    c_df: pd.DataFrame = p6["changes_df"]
    q_df: pd.DataFrame = p6["queue_df"]
    link_sum: dict[str, Any] = p6["linkage_summary"]
    link_df: pd.DataFrame = p6["linkage_df"]
    payload: dict[str, Any] = p6["records_payload"]

    au_obs = v_df[(v_df["modality"] == "audio") & (v_df["entity_type"] == "observation")]
    im_obs = v_df[(v_df["modality"] == "image") & (v_df["entity_type"] == "observation")]
    clusters_df = v_df[v_df["entity_type"] == "cluster"]
    n_candidates = int((v_df["final_verdict"] == "candidate_biological_pattern").sum())

    # Top-line metrics (strictly from Stage 2 integrated verdicts, NEVER mixed with legacy!)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _metric_card("Audio Observations", len(au_obs), f"{int((au_obs['final_verdict']=='known_species').sum())} known · {int((au_obs['final_verdict']=='noise_or_artefact').sum())} artefact")
    with c2:
        _metric_card("Image Observations", len(im_obs), f"{int((im_obs['final_verdict']=='known_species').sum())} known · {int((im_obs['final_verdict']=='ambiguous_insufficient_evidence').sum())} ambiguous")
    with c3:
        _metric_card("Downgraded Records", len(c_df), "Full audit trail below")
    with c4:
        _metric_card("Candidate Patterns", n_candidates, "All 7 gates enforced")
    with c5:
        _metric_card("Cross-Modal Links", int(link_sum["real_cross_modal_links_created"]), "Independent datasets")

    st.info(
        f"**Primary Verdict System:** Stage 2 integrated verdicts are authoritative "
        f"(dataset labels used: `{payload['dataset_labels_used_in_decision_logic']}`, "
        f"thresholds modified: `{payload['thresholds_modified']}`, "
        f"synthetic records excluded/count: `{p6['synthetic_excluded']}`). "
        f"Legacy tab (Sections 1–9) carries the disclaimer: *{LEGACY_WARNING_TEXT}*"
    )

    # Final verdict counts by modality (observations)
    st.markdown("#### Final Integrated Verdicts by Modality (Observations)")
    obs_only = v_df[v_df["entity_type"] == "observation"]
    grp = obs_only.groupby(["modality", "final_verdict"]).size().reset_index(name="count")
    fig = px.bar(
        grp,
        x="modality",
        y="count",
        color="final_verdict",
        color_discrete_map=VERDICT_COLORS,
        text="count",
        barmode="stack",
        category_orders={"modality": ["audio", "image"]},
        labels={"modality": "Modality", "count": "Observations", "final_verdict": "Final Verdict"},
    )
    fig.update_layout(height=300, plot_bgcolor="white", legend_title_text="Stage 2 Verdict")
    st.plotly_chart(fig, use_container_width=True)

    # Summary table of final vs original
    st.markdown("#### Original vs Integrated Verdict Counts")
    sum_rows = []
    for label, sub in (("Audio obs", au_obs), ("Image obs", im_obs), ("Clusters (audio+image)", clusters_df)):
        row = {"Scope": label, "Total": len(sub)}
        for vk in ("known_species", "ambiguous_insufficient_evidence", "noise_or_artefact", "candidate_biological_pattern"):
            row[f"orig_{vk}"] = int((sub["original_verdict"] == vk).sum())
            row[f"final_{vk}"] = int((sub["final_verdict"] == vk).sum())
        sum_rows.append(row)
    st.dataframe(pd.DataFrame(sum_rows), use_container_width=True, hide_index=True)

    # Quality & Missing Quality Disclosure
    st.markdown("#### Evidence Quality Coverage (Missing Quality = `not_available`)")
    qc1, qc2 = st.columns(2)
    with qc1:
        au_q = au_obs["quality_status"].value_counts().to_dict()
        st.write(f"**Audio (`n={len(au_obs)}`):** available `{au_q.get('available', 0)}`, not_available `{au_q.get('not_available', 0)}`")
        st.dataframe(au_obs["quality_tier"].value_counts().rename_axis("tier").reset_index(name="count"), use_container_width=True, hide_index=True)
    with qc2:
        im_q = im_obs["quality_status"].value_counts().to_dict()
        st.write(f"**Image (`n={len(im_obs)}`):** available `{im_q.get('available', 0)}`, **not_available `{im_q.get('not_available', 0)}`** *(never shown as good quality)*")
        st.dataframe(im_obs["quality_tier"].value_counts().rename_axis("tier").reset_index(name="count"), use_container_width=True, hide_index=True)

    # Downgrade Audit Trail (original vs downgraded + unconfirmed possible_match)
    st.markdown(f"#### Downgrade Audit Trail (`changes.csv`, `n={len(c_df)}`)")
    st.caption("Image `matched_known_bank` matches are shown separately as `possible_match` (`possible_match_unconfirmed`), never as confirmed species identifications.")
    show_cols = [c for c in ("entity_id", "entity_type", "modality", "original_verdict", "final_verdict", "change_reasons", "possible_match", "match_confirmation_status", "quality_status") if c in c_df.columns]
    st.dataframe(c_df[show_cols], use_container_width=True, hide_index=True)

    # Investigation Queue & Priority Inspector
    st.markdown(f"#### Investigation Queue (`candidate_queue.csv`, `n={len(q_df)}`)")
    q_counts = q_df["priority_label"].value_counts().to_dict()
    qp1, qp2, qp3, qp4 = st.columns(4)
    with qp1:
        _metric_card("Critical (1)", int(q_counts.get("critical", 0)))
    with qp2:
        _metric_card("High (2)", int(q_counts.get("high", 0)))
    with qp3:
        _metric_card("Medium (3)", int(q_counts.get("medium", 0)))
    with qp4:
        _metric_card("Low (4)", int(q_counts.get("low", 0)))

    p_filt = st.selectbox("Filter queue priority", ["All", "critical", "high", "medium", "low"], key="p6_q_prio")
    q_sub = q_df if p_filt == "All" else q_df[q_df["priority_label"] == p_filt]
    st.dataframe(q_sub.head(100), use_container_width=True, hide_index=True)

    # Six Ordered Falsification Checks Inspector
    st.markdown("#### Six Ordered Falsification Checks Inspector")
    rec_map = {r["entity_id"]: r for r in payload["records"]}
    sel_id = st.selectbox("Select record to inspect 6 checks", sorted(rec_map.keys()), key="p6_rec_sel")
    rec = rec_map[sel_id]
    st.write(
        f"**Verdict:** `{rec['original_verdict']}` → **`{rec['final_verdict']}`** · "
        f"**Possible match (unconfirmed):** `{rec['possible_match'] or '—'}` · "
        f"**Quality:** `{rec['quality_status']}` (`{rec['quality_tier']}`) · "
        f"**Linkage:** `{rec['link_status']}`"
    )
    st.dataframe(pd.DataFrame(rec["checks"]), use_container_width=True, hide_index=True)

    # Candidate Patterns & Seven Promotion Gates
    st.markdown("#### Candidate Biological Patterns & Seven Promotion Gates")
    if n_candidates == 0:
        st.info("**0 qualifying `candidate_biological_pattern` verdicts.** No cluster satisfies all seven Phase 4 promotion gates. HDBSCAN outliers never automatically represent unknown species.")
    cluster_recs = [r for r in payload["records"] if r["entity_type"] == "cluster"]
    gate_rows = []
    for cr in cluster_recs:
        row = {
            "cluster_id": cr["entity_id"],
            "modality": cr["modality"],
            "size": cr.get("cluster_size", 0),
            "orig_verdict": cr["original_verdict"],
            "final_verdict": cr["final_verdict"],
            "possible_match_unconfirmed": cr.get("possible_match", ""),
            "failed_gates": ";".join(cr.get("failed_gates", [])),
        }
        for gk, gv in cr.get("gates", {}).items():
            row[gk] = bool(gv)
        gate_rows.append(row)
    st.dataframe(pd.DataFrame(gate_rows), use_container_width=True, hide_index=True)

    # Cross-Modal Evidence Linkage (Stage 3)
    st.markdown("#### Cross-Modal Evidence Linkage (Stage 3)")
    st.write(
        f"Real cross-modal links created: **`{link_sum['real_cross_modal_links_created']}`** · "
        f"Shared verified physical stations: **`{len(link_sum['shared_verified_stations'])}`** · "
        f"Relationship counts: `{link_sum['relationship_counts']}`"
    )
    st.dataframe(link_df, use_container_width=True, hide_index=True)

    # Explicit Data Provenance & Limitations
    st.markdown("#### Data Provenance & Mandatory Limitations")
    st.warning(
        "- **Independent datasets:** BirdCLEF 2024 audio and CCT20 camera-trap images are independent; they do NOT corroborate each other.\n"
        "- **Geographic mismatch:** CCT20 represents **US California/Southwest fauna**, **NOT Western Ghats fauna**.\n"
        "- **Missing cross-modal timestamps:** BirdCLEF lacks verified capture timestamps matching CCT20 event windows.\n"
        "- **Missing shared stations:** CCT20 and BirdCLEF share zero verified physical station identifiers.\n"
        "- **Unconfirmed image matches:** All image `matched_known_bank` matches are downgraded to `ambiguous_insufficient_evidence` (`reference_match_unconfirmed`); matched labels appear solely as `possible_match`.\n"
        "- **Unavailable image quality:** `475 / 480` image records lack local pixel-quality assessment and display explicitly as `not_available` — never as good/clean quality."
    )
