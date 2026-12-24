"""ARANYA — Central Falsification Engine Dashboard (Streamlit).

Displays real project data from Person 1 (BirdCLEF 2024 audio), Person 2 (CCT20
camera-trap detection), optional Person 3 (BioCLIP 2 when available), and the
Central Falsification Engine outputs under `outputs/falsification/`.

Run from project root:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.phase6_view import (  # noqa: E402
    LEGACY_WARNING_TEXT,
    load_phase6_data as _load_p6_data_raw,
    render_phase6_section10,
)
from src.falsification_engine.pipeline import run_falsification_pipeline  # noqa: E402

FALS_DIR = PROJECT_ROOT / "outputs" / "falsification"
AUDIO_DIR = PROJECT_ROOT / "outputs" / "audio"
IMAGE_DIR = PROJECT_ROOT / "outputs" / "images"
OPEN_SET_DIR = PROJECT_ROOT / "outputs" / "v2" / "open_set"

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
STATUS_COLORS = {
    "passed": "#1f7a4c",
    "failed": "#dc2626",
    "inconclusive": "#d97706",
    "not_available": "#64748b",
}

SECTIONS = [
    "1. Project Overview",
    "2. Audio Observations",
    "3. Camera-Trap Observations",
    "4. Similarity & Clustering",
    "5. Falsification Test Results",
    "6. Evidence Ledger",
    "7. Investigation Queue",
    "8. Verdict Explorer",
    "9. Data Quality & System Status",
]


@st.cache_data(show_spinner=False)
def load_phase6_data() -> dict:
    """Read-only loader for Phase 6 Stage 2 & Stage 3 evidence outputs."""
    return _load_p6_data_raw(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict:
    """Load real outputs read-only (never overwrites protected outputs/falsification/)."""
    if not (FALS_DIR / "evidence_records.json").exists():
        raise FileNotFoundError(
            f"Protected legacy baseline missing at {FALS_DIR / 'evidence_records.json'}. "
            "Auto-regeneration is disabled to prevent overwriting protected outputs."
        )

    bundle = json.loads((FALS_DIR / "evidence_records.json").read_text(encoding="utf-8"))
    system_status = json.loads((FALS_DIR / "system_status.json").read_text(encoding="utf-8"))
    tests_df = pd.read_csv(FALS_DIR / "falsification_results.csv")
    verdicts_df = pd.read_csv(FALS_DIR / "verdicts.csv")
    queue_df = pd.read_csv(FALS_DIR / "investigation_queue.csv")

    audio_meta = pd.read_csv(AUDIO_DIR / "audio_metadata.csv")
    audio_qual = pd.read_csv(AUDIO_DIR / "audio_quality_report.csv")
    audio_bnet = pd.read_csv(AUDIO_DIR / "birdnet_results.csv")
    audio_seg = pd.read_csv(AUDIO_DIR / "birdnet_segments.csv")
    audio_idx = pd.read_csv(AUDIO_DIR / "audio_embedding_index.csv")
    audio_sim = pd.read_csv(AUDIO_DIR / "audio_similarity_matrix.csv", index_col=0)
    audio_sens = pd.read_csv(AUDIO_DIR / "audio_hdbscan_sensitivity.csv")
    audio_queue = pd.read_csv(AUDIO_DIR / "audio_investigation_queue.csv")

    img_det = pd.read_csv(IMAGE_DIR / "megadetector_detections.csv")
    img_meta = pd.read_csv(IMAGE_DIR / "image_metadata.csv")

    open_set_status = None
    open_set_df = None
    if (OPEN_SET_DIR / "integration_status.json").exists() and (OPEN_SET_DIR / "baseline_48_open_set_verdicts.csv").exists():
        open_set_status = json.loads((OPEN_SET_DIR / "integration_status.json").read_text(encoding="utf-8"))
        open_set_df = pd.read_csv(OPEN_SET_DIR / "baseline_48_open_set_verdicts.csv")

    return {
        "bundle": bundle,
        "system_status": system_status,
        "tests_df": tests_df,
        "verdicts_df": verdicts_df,
        "queue_df": queue_df,
        "audio_meta": audio_meta,
        "audio_qual": audio_qual,
        "audio_bnet": audio_bnet,
        "audio_seg": audio_seg,
        "audio_idx": audio_idx,
        "audio_sim": audio_sim,
        "audio_sens": audio_sens,
        "audio_queue": audio_queue,
        "img_det": img_det,
        "img_meta": img_meta,
        "open_set_status": open_set_status,
        "open_set_df": open_set_df,
    }


def badge_html(label: str, color: str) -> str:
    return (
        f'<span style="display:inline-block;padding:2px 9px;border-radius:12px;'
        f'background:{color};color:white;font-size:0.78rem;font-weight:600;'
        f'letter-spacing:0.01em;">{label}</span>'
    )


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1280px; }
        .aranya-banner {
            background: linear-gradient(120deg, #0f3d2e 0%, #1b5e46 65%, #236f57 100%);
            color: #f8fafc;
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            margin-bottom: 1rem;
        }
        .aranya-banner h1 { margin: 0; font-size: 1.65rem; letter-spacing: 0.02em; color: #ffffff; }
        .aranya-banner p { margin: 0.35rem 0 0 0; font-size: 0.92rem; color: #d1fae5; }
        .metric-card {
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            background: #f8fafc;
        }
        .metric-card .label { font-size: 0.78rem; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }
        .metric-card .value { font-size: 1.55rem; font-weight: 700; color: #0f172a; margin-top: 0.15rem; }
        .metric-card .sub { font-size: 0.78rem; color: #64748b; margin-top: 0.15rem; }
        .note-box {
            border-left: 4px solid #1f7a4c;
            background: #f0fdf4;
            padding: 0.65rem 0.9rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.88rem;
            color: #14532d;
            margin-bottom: 0.8rem;
        }
        .warn-box {
            border-left: 4px solid #d97706;
            background: #fffbeb;
            padding: 0.65rem 0.9rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.88rem;
            color: #78350f;
            margin-bottom: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str | int, sub: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def render_overview(data: dict) -> None:
    st.markdown(
        """
        <div class="aranya-banner">
          <h1>ARANYA — Evidence-Based Biodiversity Discovery</h1>
          <p>OOTY HACKS 2026 · Mission 02: Beyond the Canopy · Central Falsification Engine Prototype</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="note-box"><strong>Core scientific principle:</strong> ARANYA actively tries to '
        '<em>disprove</em> unusual observations before escalating them. '
        'No observation is ever declared a confirmed new species.</div>',
        unsafe_allow_html=True,
    )

    status = data["system_status"]
    bc_avail = status["bioclip_status"].get("available", False)
    if not bc_avail:
        st.markdown(
            '<div class="warn-box"><strong>Integration status:</strong> Person 3 (<strong>BioCLIP 2</strong> '
            'image embeddings) is <strong>pending</strong> — camera-trap animal detections honestly return '
            '<code>ambiguous_insufficient_evidence</code> rather than guessing species identity. '
            'Audio embeddings use <strong>BirdNET v2.4</strong> (<code>is_perch=False</code>), not Google Perch v2. '
            'BirdCLEF 2024 audio and CCT20 images remain <strong>strictly unlinked</strong> (independent datasets).</div>',
            unsafe_allow_html=True,
        )
    else:
        bc_shape = status["bioclip_status"].get("shape")
        bc_model = status["bioclip_status"].get("model_name")
        st.markdown(
            f'<div class="warn-box"><strong>Integration status:</strong> <strong>BioCLIP 2</strong> embeddings '
            f'(<code>{bc_model}</code>, shape <code>{bc_shape}</code>) are connected; '
            + (
                f'Phase 3.1 label-free open-set banks (<code>{data["open_set_status"]["audio_bank"]["n_classes"]}</code> WG audio species, '
                f'<code>{data["open_set_status"]["image_bank"]["n_classes"]}</code> CCT20 US fauna classes) are attached in Section 9 '
                f'with leave-self-out exclusion (<code>{data["open_set_status"]["audio_bank"]["self_match_observations_excluded"]}</code> audio, '
                f'<code>{data["open_set_status"]["image_bank"]["self_match_observations_excluded"]}</code> image excluded). '
                if data.get("open_set_status")
                else 'however, no verified taxonomic reference bank is attached yet, so animal crops stay <code>ambiguous_insufficient_evidence</code>. '
            )
            + f'Audio embeddings use <strong>BirdNET v2.4</strong> (<code>is_perch=False</code>), repeatability is untested '
            f'for single-recording audio species, and BirdCLEF 2024 audio &amp; CCT20 images remain '
            f'<strong>strictly unlinked</strong> (0 cross-modal links).</div>',
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    vc = status.get("verdict_counts", {})
    with c1:
        render_metric_card("Total Observations", status["total_observations"], f"{status['audio_observations']} audio · {status['image_observations']} image")
    with c2:
        render_metric_card("Known Species", vc.get("known_species", 0), "BirdNET + label match")
    with c3:
        render_metric_card("Noise / Artefact", vc.get("noise_or_artefact", 0), "Vehicle / person triggers")
    with c4:
        render_metric_card("Candidate Patterns", vc.get("candidate_biological_pattern", 0), "Not confirmed new species")
    with c5:
        c5_sub = (
            "Needs taxonomic / human review"
            if bc_avail
            else "Needs review or BioCLIP 2"
        )
        render_metric_card("Ambiguous / Insufficient", vc.get("ambiguous_insufficient_evidence", 0), c5_sub)

    st.markdown("#### Verdict Distribution by Modality")
    vdf = data["verdicts_df"]
    grp = vdf.groupby(["modality", "primary_verdict"]).size().reset_index(name="count")
    grp["verdict_label"] = grp["primary_verdict"].map(VERDICT_LABELS)
    fig = px.bar(
        grp,
        x="modality",
        y="count",
        color="primary_verdict",
        color_discrete_map=VERDICT_COLORS,
        text="count",
        barmode="stack",
        labels={"modality": "Modality", "count": "Observations", "primary_verdict": "Primary Verdict"},
        category_orders={"modality": ["audio", "image"]},
    )
    fig.update_layout(height=340, legend_title_text="Verdict", plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Key Falsification Highlights (Real Data)")
    aq = data["audio_queue"]
    vdf_aud = vdf[vdf["modality"] == "audio"][["source_filename", "primary_verdict"]]
    aq_v = aq.merge(vdf_aud, left_on="filename", right_on="source_filename", how="left")
    known_outliers = aq_v[
        (aq_v["ev5_hdbscan_cluster_id"] == -1) & (aq_v["primary_verdict"] == "known_species")
    ].sort_values("ev3_birdnet_confidence", ascending=False)

    img_det = data["img_det"]
    empty_with_person = img_det[
        (img_det["dataset_species_label"] == "empty") & (img_det["detection_category"] == "person")
    ]
    aud_mismatch = aq_v[
        (aq_v["birdnet_matches_dataset_label"] == False) & (aq_v["birdnet_prediction"].notna())  # noqa: E712
    ]
    n_animal_crops = int(img_det["crop_filename"].notna().sum())
    n_untested_rep = int(
        (aq["ev7_repeatability_status"] == "untested_single_recording_per_species").sum()
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if len(known_outliers) > 0:
            examples = ", ".join(
                f"`{r.primary_label}` ({r.dataset_common_name}, `{r.ev3_birdnet_confidence:.4f}`)"
                for r in known_outliers.head(2).itertuples()
            )
            st.info(
                "**Outlier ≠ Unknown Species**\n\n"
                f"{len(known_outliers)} HDBSCAN outlier (`-1`) audio recordings remain **`known_species`** "
                f"(e.g., {examples})."
            )
        else:
            st.info("**Outlier ≠ Unknown Species**\n\nNo HDBSCAN outliers classified as `known_species` in current outputs.")
    with col_b:
        parts = []
        if len(empty_with_person) > 0:
            ex_img = str(empty_with_person["image_filename"].iloc[0])[:8]
            confs = ", ".join(f"`{float(c):.3f}`" for c in empty_with_person["detection_confidence"].tolist()[:2])
            parts.append(
                f"CCT20 frame `{ex_img}...` is labeled `empty`, yet MegaDetector detected "
                f"**`{len(empty_with_person)}` person(s)** ({confs})."
            )
        if len(aud_mismatch) > 0:
            r0 = aud_mismatch.sort_values("ev3_birdnet_confidence", ascending=False).iloc[0]
            parts.append(
                f"Audio `{r0['primary_label']}` ({r0['dataset_common_name']}) matched "
                f"*{r0['birdnet_prediction']}* (`{float(r0['ev3_birdnet_confidence']):.3f}`)."
            )
        st.warning(
            "**Dataset Labels ≠ Ground Truth**\n\n"
            + (" ".join(parts) if parts else "No label/model disagreements detected in current outputs.")
        )
    with col_c:
        if not bc_avail:
            st.error(
                "**Missing Evidence ≠ Failure**\n\n"
                f"All `{n_animal_crops}` animal crops await Person 3's **BioCLIP 2** embeddings (`not_available`), "
                f"and repeatability is untested for `{n_untested_rep}` single-recording audio species — "
                "so ARANYA holds them as **`ambiguous_insufficient_evidence`**."
            )
        else:
            bc_model = status["bioclip_status"].get("model_name") or "BioCLIP 2"
            bc_shape = status["bioclip_status"].get("shape")
            st.info(
                "**Missing Evidence ≠ Failure**\n\n"
                f"**`{n_animal_crops}`** animal crops have `{bc_model}` embeddings (`{bc_shape}`), "
                f"but no verified taxonomic reference bank is attached yet and repeatability is untested "
                f"for `{n_untested_rep}` single-recording audio species — safely held as **`ambiguous_insufficient_evidence`**."
            )


def render_audio_observations(data: dict) -> None:
    st.subheader("Audio Observations — BirdCLEF 2024 (Western Ghats Sample)")
    st.caption(
        "Source: frozen Person 1 pipeline (`outputs/audio/`). Model: BirdNET v2.4 (`fp16` LiteRT). "
        "Embeddings: BirdNET v2.4 fallback (`is_perch=False`). Zero links to CCT20 images."
    )
    aq = data["audio_queue"].merge(
        data["audio_meta"][["filename", "latitude", "longitude", "rating", "type", "url"]],
        on="filename",
        how="left",
    )
    verdicts_aud = data["verdicts_df"][data["verdicts_df"]["modality"] == "audio"][
        ["source_filename", "observation_id", "primary_verdict"]
    ]
    merged = aq.merge(verdicts_aud, left_on="filename", right_on="source_filename", how="left")

    col1, col2 = st.columns([2, 1])
    with col1:
        search = st.text_input("Search species or filename", key="aud_search")
    with col2:
        match_filter = st.selectbox("Dataset label match", ["All", "Matches", "Mismatch / No detection"], key="aud_match")

    filt = merged.copy()
    if search:
        s = search.lower()
        filt = filt[
            filt["dataset_common_name"].fillna("").str.lower().str.contains(s)
            | filt["birdnet_prediction"].fillna("").str.lower().str.contains(s)
            | filt["filename"].str.lower().str.contains(s)
        ]
    if match_filter == "Matches":
        filt = filt[filt["birdnet_matches_dataset_label"] == True]  # noqa: E712
    elif match_filter == "Mismatch / No detection":
        filt = filt[filt["birdnet_matches_dataset_label"] == False]  # noqa: E712

    show_cols = [
        "observation_id",
        "dataset_common_name",
        "birdnet_prediction",
        "ev3_birdnet_confidence",
        "birdnet_matches_dataset_label",
        "duration_sec",
        "silence_ratio",
        "ev5_hdbscan_cluster_id",
        "ev4_nearest_neighbor_similarity",
        "primary_verdict",
    ]
    st.dataframe(filt[show_cols], use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_conf = px.bar(
            merged.sort_values("ev3_birdnet_confidence", ascending=True),
            x="ev3_birdnet_confidence",
            y="dataset_common_name",
            color="primary_verdict",
            color_discrete_map=VERDICT_COLORS,
            orientation="h",
            title="Top-1 BirdNET Confidence by Recording",
            labels={"ev3_birdnet_confidence": "Raw BirdNET Confidence", "dataset_common_name": "Dataset Label"},
        )
        fig_conf.update_layout(height=480, plot_bgcolor="white")
        st.plotly_chart(fig_conf, use_container_width=True)
    with c2:
        fig_map = px.scatter(
            merged,
            x="longitude",
            y="latitude",
            color="primary_verdict",
            color_discrete_map=VERDICT_COLORS,
            hover_data=["dataset_common_name", "birdnet_prediction", "ev3_birdnet_confidence", "filename"],
            title="BirdCLEF 2024 Sample Locations (Western Ghats)",
            size="duration_sec",
        )
        fig_map.update_layout(height=480, plot_bgcolor="white")
        st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("#### Segment-Level BirdNET Timeline (`birdnet_segments.csv`)")
    chosen_file = st.selectbox("Inspect recording segments", merged["filename"].tolist(), key="seg_file")
    segs = data["audio_seg"][data["audio_seg"]["filename"] == chosen_file].sort_values(["start_time", "confidence"], ascending=[True, False])
    if len(segs) == 0:
        bnet_thr = (
            float(data["audio_bnet"]["confidence_threshold"].dropna().iloc[0])
            if "confidence_threshold" in data["audio_bnet"].columns
            and data["audio_bnet"]["confidence_threshold"].notna().any()
            else None
        )
        thr_note = f" ({bnet_thr:.2f})" if bnet_thr is not None else ""
        st.info(f"No BirdNET segment detections above threshold{thr_note} for `{chosen_file}`.")
    else:
        fig_seg = px.scatter(
            segs,
            x="start_time",
            y="confidence",
            color="common_name",
            hover_data=["end_time", "scientific_name", "confidence"],
            title=f"Segment Detections for {chosen_file} ({len(segs)} rows)",
            labels={"start_time": "Segment Start (s)", "confidence": "Confidence", "common_name": "Predicted Species"},
        )
        fig_seg.update_layout(height=300, plot_bgcolor="white")
        st.plotly_chart(fig_seg, use_container_width=True)
        st.dataframe(segs[["start_time", "end_time", "common_name", "scientific_name", "confidence"]], use_container_width=True, hide_index=True)


def render_camera_trap_observations(data: dict) -> None:
    st.subheader("Camera-Trap Observations — CCT20 + MegaDetector V6")
    st.caption(
        "Source: Person 2 pipeline (`outputs/images/`). Model: `MDV6-yolov9-c` (detects `animal`, `person`, `vehicle` only — "
        "NOT species identity). Zero links to BirdCLEF 2024 audio recordings."
    )
    det = data["img_det"].copy()
    v_img = data["verdicts_df"][data["verdicts_df"]["modality"] == "image"][["observation_id", "primary_verdict"]]
    det = det.merge(v_img, on="observation_id", how="left")

    col1, col2, col3 = st.columns(3)
    with col1:
        cat_sel = st.multiselect("Detection category", sorted(det["detection_category"].dropna().unique().tolist()), default=sorted(det["detection_category"].dropna().unique().tolist()))
    with col2:
        status_sel = st.multiselect("Processing status", sorted(det["processing_status"].dropna().unique().tolist()), default=sorted(det["processing_status"].dropna().unique().tolist()))
    with col3:
        lbl_search = st.text_input("Search dataset label or filename", key="img_search")

    filt = det[det["detection_category"].isin(cat_sel) & det["processing_status"].isin(status_sel)]
    if lbl_search:
        s = lbl_search.lower()
        filt = filt[
            filt["dataset_species_label"].fillna("").str.lower().str.contains(s)
            | filt["image_filename"].str.lower().str.contains(s)
            | filt["observation_id"].str.lower().str.contains(s)
        ]

    c1, c2 = st.columns(2)
    with c1:
        cat_counts = det["detection_category"].value_counts().reset_index()
        cat_counts.columns = ["category", "count"]
        fig_cat = px.bar(cat_counts, x="category", y="count", text="count", color="category", title=f"MegaDetector Category Counts ({len(det)} rows)")
        fig_cat.update_layout(height=300, plot_bgcolor="white", showlegend=False)
        st.plotly_chart(fig_cat, use_container_width=True)
    with c2:
        conf_df = det[det["detection_confidence"].notna() & (det["detection_category"] != "empty")]
        fig_box = px.strip(
            conf_df,
            x="detection_category",
            y="detection_confidence",
            color="primary_verdict",
            color_discrete_map=VERDICT_COLORS,
            hover_data=["observation_id", "dataset_species_label"],
            title="MegaDetector Detection Confidence Distribution",
        )
        fig_box.update_layout(height=300, plot_bgcolor="white")
        st.plotly_chart(fig_box, use_container_width=True)

    st.dataframe(
        filt[
            [
                "observation_id",
                "dataset_species_label",
                "detection_category",
                "detection_confidence",
                "location_id",
                "capture_timestamp",
                "processing_status",
                "primary_verdict",
                "crop_filename",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Crop Preview (Shown When Local Crop Exists on Disk)")
    crop_rows = filt.dropna(subset=["crop_filename"])
    if len(crop_rows) == 0:
        st.info("No animal crops match the current filter.")
    else:
        chosen_obs = st.selectbox("Select crop observation", crop_rows["observation_id"].tolist(), key="crop_preview_sel")
        row = crop_rows[crop_rows["observation_id"] == chosen_obs].iloc[0]
        cp = PROJECT_ROOT / str(row["crop_filename"])
        col_img, col_info = st.columns([1, 2])
        with col_img:
            if cp.exists():
                st.image(Image.open(cp), caption=f"{row['observation_id']} (label: {row['dataset_species_label']})", use_container_width=True)
            else:
                st.info("Crop image binary is not present locally (raw/crop media are excluded from Git).")
        with col_info:
            st.write(
                {
                    "observation_id": row["observation_id"],
                    "parent_image": row["image_filename"],
                    "dataset_label": row["dataset_species_label"],
                    "detection_category": row["detection_category"],
                    "detection_confidence": float(row["detection_confidence"]),
                    "bbox_xywh_norm": [row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"]],
                    "location_id": row["location_id"],
                    "capture_timestamp": row["capture_timestamp"],
                    "latitude": None,
                    "longitude": None,
                    "verdict": row["primary_verdict"],
                }
            )


def render_similarity_and_clustering(data: dict) -> None:
    st.subheader("Similarity & Clustering (Audio Embeddings + HDBSCAN)")
    st.warning(
        "**Embedding disclosure:** Audio embeddings are **BirdNET v2.4** (`20 × 1024`, L2-normalized, **`is_perch=False`**), "
        "not Google Perch v2. "
        + (
            f"BioCLIP 2 image embeddings (`{data['system_status']['bioclip_status'].get('shape')}`, "
            f"`{data['system_status']['bioclip_status'].get('model_name')}`) are connected — image clustering is not yet executed."
            if data["system_status"]["bioclip_status"].get("available")
            else "Image similarity/clustering is **not available** yet because **BioCLIP 2** (Person 3) is pending."
        )
    )

    sim_df = data["audio_sim"].copy()
    aq = data["audio_queue"].set_index("filename")
    labels = [f"{aq.loc[fn, 'primary_label']} ({fn.split('/')[-1].replace('.ogg', '')})" if fn in aq.index else fn for fn in sim_df.index]
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=sim_df.values,
            x=labels,
            y=labels,
            colorscale="Viridis",
            zmin=0.4,
            zmax=1.0,
            colorbar=dict(title="Cosine Sim"),
        )
    )
    fig_hm.update_layout(title="20×20 Audio Embedding Cosine Similarity Matrix", height=540, xaxis_tickangle=-45)
    st.plotly_chart(fig_hm, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### HDBSCAN Parameter Sensitivity (`audio_hdbscan_sensitivity.csv`)")
        st.dataframe(data["audio_sens"], use_container_width=True, hide_index=True)
        sens_df = data["audio_sens"]
        if len(sens_df) > 0:
            n_runs = len(sens_df)
            n_uniq_c = sens_df["n_clusters"].nunique()
            n_uniq_o = sens_df["n_outliers"].nunique()
            r0 = sens_df.iloc[0]
            if n_uniq_c == 1 and n_uniq_o == 1:
                st.caption(
                    f"Across all `{n_runs}` tested `(min_cluster_size, min_samples)` settings, "
                    f"HDBSCAN yielded `{int(r0['n_clusters'])}` clusters (`{r0['cluster_sizes']}`) "
                    f"and `{int(r0['n_outliers'])}` outliers (`{float(r0['outlier_fraction']):.2f}`)."
                )
            else:
                st.caption(
                    f"Tested `{n_runs}` `(min_cluster_size, min_samples)` settings: "
                    f"clusters ranged `{int(sens_df['n_clusters'].min())}–{int(sens_df['n_clusters'].max())}`, "
                    f"outliers ranged `{int(sens_df['n_outliers'].min())}–{int(sens_df['n_outliers'].max())}`."
                )
    with c2:
        st.markdown("#### Nearest-Neighbor Similarity vs BirdNET Confidence")
        aq_df = data["audio_queue"].copy()
        fig_sc = px.scatter(
            aq_df,
            x="ev4_nearest_neighbor_similarity",
            y="ev3_birdnet_confidence",
            color=aq_df["ev5_hdbscan_cluster_id"].astype(str),
            symbol="birdnet_matches_dataset_label",
            hover_data=["dataset_common_name", "birdnet_prediction", "ev4_nearest_neighbor_species"],
            labels={
                "ev4_nearest_neighbor_similarity": "Nearest-Neighbor Cosine Sim",
                "ev3_birdnet_confidence": "BirdNET Confidence",
                "color": "HDBSCAN Cluster",
            },
            title="Proving Outlier ≠ Unknown Species",
        )
        fig_sc.update_layout(height=360, plot_bgcolor="white")
        st.plotly_chart(fig_sc, use_container_width=True)


def render_falsification_results(data: dict) -> None:
    st.subheader("Falsification Test Results (6 Tests × 48 Observations)")
    tdf = data["tests_df"]

    col1, col2, col3 = st.columns(3)
    with col1:
        mod_f = st.selectbox("Modality", ["All", "audio", "image"], key="ft_mod")
    with col2:
        test_f = st.multiselect("Test", sorted(tdf["test_name"].unique().tolist()), default=sorted(tdf["test_name"].unique().tolist()), key="ft_test")
    with col3:
        stat_f = st.multiselect("Status", ["passed", "failed", "inconclusive", "not_available"], default=["passed", "failed", "inconclusive", "not_available"], key="ft_stat")

    filt = tdf[tdf["test_name"].isin(test_f) & tdf["status"].isin(stat_f)]
    if mod_f != "All":
        filt = filt[filt["modality"] == mod_f]

    grp = filt.groupby(["test_name", "status"]).size().reset_index(name="count")
    fig = px.bar(
        grp,
        x="test_name",
        y="count",
        color="status",
        color_discrete_map=STATUS_COLORS,
        text="count",
        barmode="stack",
        title="Test Outcome Breakdown",
        labels={"test_name": "Falsification Test", "count": "Observations", "status": "Status"},
    )
    fig.update_layout(height=360, plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

    st.caption("`not_available` means required upstream evidence does not exist yet — it is **never** treated as a failed biological hypothesis.")
    st.dataframe(filt[["observation_id", "modality", "test_name", "status", "explanation", "data_limitations"]], use_container_width=True, hide_index=True)


def render_evidence_ledger(data: dict) -> None:
    st.subheader("Evidence Ledger — Supporting vs Contradicting")
    vdf = data["verdicts_df"]
    mod_f = st.selectbox("Filter modality", ["All", "audio", "image"], key="led_mod")
    sub = vdf if mod_f == "All" else vdf[vdf["modality"] == mod_f]
    chosen = st.selectbox("Select observation", sub["observation_id"].tolist(), key="led_obs")

    verdict_map = {v["observation_id"]: v for v in data["bundle"]["verdicts"]}
    rec_map = {r["observation_id"]: r for r in data["bundle"]["records"]}
    v = verdict_map[chosen]
    r = rec_map[chosen]

    st.markdown(
        f"**{v['observation_id']}** &nbsp; "
        + badge_html(VERDICT_LABELS[v["primary_verdict"]], VERDICT_COLORS[v["primary_verdict"]])
        + f" &nbsp; `modality={v['modality']}` &nbsp; `link_status={v['link_status']}`",
        unsafe_allow_html=True,
    )
    st.write(f"**Explanation:** {v['explanation']}")
    st.write(f"**Recommended next action:** {v['recommended_next_investigation']}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### Supporting Evidence")
        if v["supporting_evidence"]:
            for item in v["supporting_evidence"]:
                st.success(item)
        else:
            st.caption("None recorded.")
    with c2:
        st.markdown("##### Contradicting / Caution Evidence")
        if v["contradicting_evidence"]:
            for item in v["contradicting_evidence"]:
                st.warning(item)
        else:
            st.caption("None recorded.")
    with c3:
        st.markdown("##### Unavailable / Missing Evidence")
        if v["missing_evidence"]:
            for item in v["missing_evidence"]:
                st.info(f"`{item}`")
        else:
            st.caption("None.")

    with st.expander("Source Trace & Raw Evidence Record"):
        st.json(r)


def render_investigation_queue(data: dict) -> None:
    st.subheader("Prioritized Investigation Queue")
    qdf = data["queue_df"].copy()

    col1, col2, col3 = st.columns(3)
    with col1:
        pf = st.multiselect("Priority", ["critical", "high", "medium", "low"], default=["critical", "high", "medium", "low"], key="q_prio")
    with col2:
        mf = st.selectbox("Modality", ["All", "audio", "image"], key="q_mod")
    with col3:
        vf = st.multiselect("Verdict", list(VERDICT_LABELS.keys()), default=list(VERDICT_LABELS.keys()), key="q_verd")

    filt = qdf[qdf["investigation_priority"].isin(pf) & qdf["preliminary_verdict"].isin(vf)]
    if mf != "All":
        filt = filt[filt["modality"] == mf]

    st.caption(f"Showing **{len(filt)} / {len(qdf)}** observations ranked by priority, unresolved contradictions, and biological interest.")
    st.dataframe(
        filt[
            [
                "priority_rank",
                "investigation_priority",
                "modality",
                "observation_id",
                "dataset_label",
                "preliminary_verdict",
                "contradicting_count",
                "tests_unavailable_count",
                "main_reason",
                "recommended_next_action",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


def render_verdict_explorer(data: dict) -> None:
    st.subheader("Verdict Explorer")
    vdf = data["verdicts_df"]
    v_choice = st.selectbox("Filter by verdict", ["All"] + list(VERDICT_LABELS.keys()), key="ve_sel")
    sub = vdf if v_choice == "All" else vdf[vdf["primary_verdict"] == v_choice]

    search = st.text_input("Search observation ID, label, or filename", key="ve_search")
    if search:
        s = search.lower()
        sub = sub[
            sub["observation_id"].str.lower().str.contains(s)
            | sub["dataset_label"].fillna("").str.lower().str.contains(s)
            | sub["source_filename"].str.lower().str.contains(s)
        ]

    verdict_map = {v["observation_id"]: v for v in data["bundle"]["verdicts"]}
    st.write(f"**{len(sub)}** matching observations (zero manufactured composite confidence scores):")
    for obs_id in sub["observation_id"].tolist()[:30]:
        v = verdict_map[obs_id]
        with st.expander(f"{obs_id} — {v['dataset_label']} ({VERDICT_LABELS[v['primary_verdict']]})"):
            st.markdown(badge_html(VERDICT_LABELS[v["primary_verdict"]], VERDICT_COLORS[v["primary_verdict"]]), unsafe_allow_html=True)
            st.write(v["explanation"])
            st.write(f"**Next step:** {v['recommended_next_investigation']}")
            tr_df = pd.DataFrame(
                [{"test_name": t["test_name"], "status": t["status"], "explanation": t["explanation"]} for t in v["test_results"]]
            )
            st.dataframe(tr_df, use_container_width=True, hide_index=True)


def render_system_status(data: dict) -> None:
    st.subheader("Data Quality & System Status")
    s = data["system_status"]

    c1, c2, c3, c4 = st.columns(4)
    audio_idx_df = data["audio_idx"]
    aud_model_label = (
        str(audio_idx_df["embedding_model"].dropna().iloc[0])
        if "embedding_model" in audio_idx_df.columns and audio_idx_df["embedding_model"].notna().any()
        else "Unknown"
    )
    with c1:
        render_metric_card("Audio Embeddings", aud_model_label, f"is_perch={s['audio_embedding_is_perch']}")
    with c2:
        render_metric_card("BioCLIP 2 Status", "Available" if s["bioclip_status"].get("available") else "Pending", "Person 3 integration hook")
    with c3:
        render_metric_card("Cross-Modal Links", s["cross_modal_links"], "Independent datasets")
    with c4:
        render_metric_card("Validation Issues", s["validation_issue_count"], "IDs, bboxes, alignment")

    st.markdown("#### Embedding Backend Verification")
    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown("**Person 1 — Audio Embeddings**")
        st.json(s["audio_embedding_status"])
    with c_b:
        st.markdown("**Person 3 — BioCLIP 2 Image Embeddings**")
        st.json(s["bioclip_status"])

    st.markdown("#### Audio Quality Summary (`audio_quality_report.csv`)")
    aq = data["audio_qual"]
    st.write(
        f"- Readable / usable: **`{int(aq['readable'].sum())} / {len(aq)}`** · "
        f"Sample rates: `{sorted(aq['sample_rate_hz'].unique().tolist())}` Hz · "
        f"Duration: `{aq['duration_sec'].min():.2f}–{aq['duration_sec'].max():.2f}` s"
    )

    st.markdown("#### Camera-Trap Metadata Summary (`image_metadata.csv`)")
    im = data["img_meta"]
    st.write(
        f"- Images processed: **`{len(im)}`** · SHA-256 unchanged: **`{int(im['sha256_unchanged'].sum())} / {len(im)}`** · "
        f"Non-null lat/lon: **`{int(im['latitude'].notna().sum())}`** (never fabricated)"
    )

    if s.get("data_warnings"):
        st.warning("Data warnings: " + "; ".join(s["data_warnings"]))
    else:
        st.success("No file-loading warnings.")

    os_st = data.get("open_set_status")
    os_df = data.get("open_set_df")
    if os_st and os_df is not None:
        st.markdown("#### Phase 3.1 Label-Free Open-Set Engine (v2 Reference Banks)")
        st.caption(
            f"Dataset labels used in verdicts: **`{os_st['dataset_labels_used_in_verdicts']}`** · "
            f"Self-match exclusions: audio **`{os_st['audio_bank']['self_match_observations_excluded']}`**, "
            f"image **`{os_st['image_bank']['self_match_observations_excluded']}`** · "
            f"Cross-modal links: **`{os_st['cross_modal_links']}`** · "
            f"CCT20 image bank region: `{os_st['image_bank']['fauna_region']}`"
        )
        oc1, oc2 = st.columns(2)
        with oc1:
            st.markdown("**Audio Bank (`audio_species_bank.npz`)**")
            st.json(os_st["audio_bank"])
        with oc2:
            st.markdown("**Image Bank (`image_species_bank.npz`)**")
            st.json(os_st["image_bank"])
        st.dataframe(
            os_df[
                [
                    "observation_id",
                    "modality",
                    "technical_status",
                    "primary_verdict",
                    "bank_status",
                    "top1_predicted",
                    "score_name",
                    "score_value",
                    "threshold_used",
                    "self_match_rows_excluded",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="ARANYA — Falsification Engine",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_styles()
    data = load_dashboard_data()

    st.sidebar.markdown("## 🌿 ARANYA")
    st.sidebar.caption("Beyond the Canopy · OOTY HACKS 2026")
    section = st.sidebar.radio("Navigate", SECTIONS)
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Observations:** {data['system_status']['total_observations']} "
        f"({data['system_status']['audio_observations']} audio, {data['system_status']['image_observations']} image)\n\n"
        f"**Audio embeddings:** BirdNET v2.4 (`is_perch=False`)\n\n"
        f"**BioCLIP 2:** {'Connected' if data['system_status']['bioclip_status'].get('available') else 'Pending (Person 3)'}\n\n"
        f"**Cross-modal links:** {data['system_status']['cross_modal_links']} (independent)"
    )
    if st.sidebar.button("Reload Cached Outputs (Read-Only)"):
        load_dashboard_data.clear()
        load_phase6_data.clear()
        st.rerun()
    st.sidebar.caption("Protected `outputs/falsification/` is never overwritten by the dashboard.")

    p6_data = load_phase6_data()
    tab_p6, tab_legacy = st.tabs(
        [
            "10. Phase 6 — Unified Evidence (Primary)",
            "Legacy Baseline View (Sections 1–9)",
        ]
    )
    with tab_p6:
        render_phase6_section10(p6_data)

    with tab_legacy:
        st.warning(LEGACY_WARNING_TEXT)
        handlers = {
            SECTIONS[0]: render_overview,
            SECTIONS[1]: render_audio_observations,
            SECTIONS[2]: render_camera_trap_observations,
            SECTIONS[3]: render_similarity_and_clustering,
            SECTIONS[4]: render_falsification_results,
            SECTIONS[5]: render_evidence_ledger,
            SECTIONS[6]: render_investigation_queue,
            SECTIONS[7]: render_verdict_explorer,
            SECTIONS[8]: render_system_status,
        }
        handlers[section](data)


if __name__ == "__main__":
    main()
