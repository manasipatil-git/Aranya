"""ARANYA Mission 12 — Stage 8 Integrated Offline Ecological Intelligence Platform.

Connects completed Mission 12 Stages 1–7 into a single offline-first Streamlit + Plotly
scientific dashboard. Strictly read-only over pre-computed CSV outputs:
  - Zero bootstrap or model refitting on load.
  - Zero network calls, zero external URLs/CDNs, zero API keys.
  - Zero BLIND occupancy label access (`occupied` forbidden on every loaded frame).
  - Strict CAL vs BLIND separation (never silently mixed or combined into a 60-unit plan).
  - Preserves `is_synthetic=True`, `is_causal_estimate=False`, `posterior_recomputed=False`,
    and `extrapolated_no_f1_overlap_in_wave` warnings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GHOST_OUT = REPO_ROOT / "outputs" / "ghost"

# Forest-inspired restrained scientific palette (no excessive gradients/animations)
PALETTE = {
    "forest": "#1F4E3D",
    "forest_dark": "#15362A",
    "sage": "#6B8E78",
    "teal": "#3D6E70",
    "amber": "#B86B1A",
    "amber_bg": "#FEF5E7",
    "rust": "#A24535",
    "rust_bg": "#FBECE9",
    "bg": "#F7F6F1",
    "card": "#FFFFFF",
    "border": "#DCE2D8",
    "ink": "#1E2A24",
    "muted": "#5A6B62",
}

REGION_COLORS = {"CENTRAL": "#3D6E70", "NORTH": "#1F4E3D", "SOUTH": "#B86B1A"}
STRATEGY_DISPLAY_LABELS: dict[str, str] = {
    "A_random_feasible_mean_500_trials_seed42": "Random (500)",
    "B_cheapest_first": "Cheapest First",
    "C_highest_uncertainty_first": "Highest Uncertainty",
    "D_ghost_expedition_milp_optimised": "MILP Optimised",
}

SENSITIVITY_Y_RANGE = (0.0, 0.65)

STATUS_LABELS = {
    "likely_persisting": "Likely persisting",
    "likely_local_loss": "Likely local loss (unconfirmed)",
    "ghost_report_suspect": "Ghost-report suspect (FP risk)",
    "silent_survivor_suspect": "Silent-survivor suspect",
    "unresolved": "Unresolved",
}

SECTIONS = (
    "A. Executive Dashboard",
    "B. Ecological Truth Engine",
    "C. Ghost Ledger",
    "D. Sensor Shadow Index",
    "E. Monitoring Sensitivity",
    "F. Ghost Expedition Planner",
)

GLOSSARY: dict[str, str] = {
    "Occupancy": "Probability that a species genuinely occupies a site during a wave — NOT individual abundance or population count.",
    "Detection probability (p₁₁)": "Probability of a positive detector report when the species is genuinely present at the site.",
    "False-report probability (p₁₀)": "Probability of a positive detector report when the species is genuinely absent (ghost report).",
    "Local extinction probability": "Modeled wave-to-wave probability of transitioning from occupied to unoccupied; NOT confirmed permanent extinction.",
    "Parameter uncertainty": "Standard deviation across B=200 CAL site-level bootstrap refits of the full observation + dynamic HMM pipeline.",
    "Model sensitivity": "Absolute difference between habitat-informed and compact HMM specifications (two-specification sensitivity, not total model uncertainty).",
    "Sensor Shadow Index (SSI)": "Exact expected posterior binary entropy (neutral 50:50 prior, 0–1) over 2^K valid visits. Higher SSI = greater monitoring-induced uncertainty.",
    "Expected information gain (EIG)": "Expected reduction in current-presence (W3) entropy (bits) from a field visit under explicitly assumed verification accuracy.",
}

CUSTOM_CSS = f"""
<style>
  .stApp {{ background-color: {PALETTE['bg']}; color: {PALETTE['ink']}; }}
  section[data-testid="stSidebar"] {{ background-color: {PALETTE['forest_dark']}; }}
  section[data-testid="stSidebar"] * {{ color: #F0F4F1 !important; }}
  section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div,
  section[data-testid="stSidebar"] input {{
    background-color: #244B3C !important; color: #FFFFFF !important; border-color: #4D7462 !important;
  }}
  .aranya-banner {{
    background-color: {PALETTE['forest']}; color: #F7F6F1; padding: 1.0rem 1.35rem;
    border-radius: 8px; border-left: 6px solid {PALETTE['sage']}; margin-bottom: 1rem;
  }}
  .aranya-banner h1 {{ margin: 0; font-size: 1.45rem; font-weight: 700; color: #FFFFFF; letter-spacing: 0.01em; }}
  .aranya-banner p {{ margin: 0.25rem 0 0 0; font-size: 0.90rem; color: #DCE6E0; }}
  .aranya-kpi {{
    background: {PALETTE['card']}; border: 1px solid {PALETTE['border']}; border-top: 3px solid {PALETTE['forest']};
    border-radius: 6px; padding: 0.65rem 0.85rem; margin-bottom: 0.5rem;
  }}
  .aranya-kpi .lbl {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: {PALETTE['muted']}; }}
  .aranya-kpi .val {{ font-size: 1.25rem; font-weight: 700; color: {PALETTE['forest_dark']}; margin-top: 0.1rem; }}
  .aranya-warn {{
    background: {PALETTE['amber_bg']}; border: 1px solid #E8C79B; border-left: 4px solid {PALETTE['amber']};
    border-radius: 5px; padding: 0.6rem 0.9rem; font-size: 0.88rem; color: #5C380C; margin: 0.6rem 0;
  }}
  .aranya-alert {{
    background: {PALETTE['rust_bg']}; border: 1px solid #E4BCB4; border-left: 4px solid {PALETTE['rust']};
    border-radius: 5px; padding: 0.6rem 0.9rem; font-size: 0.88rem; color: #5C2117; margin: 0.6rem 0;
  }}
</style>
"""


def _read_safe_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required Mission 12 output missing: {path.name}")
    df = pd.read_csv(path)
    if "occupied" in df.columns:
        raise ValueError(f"Forbidden occupancy label column detected in {path.name}")
    return df


def load_ghost_platform_data(out_dir: Path = GHOST_OUT) -> dict[str, pd.DataFrame]:
    """Load pre-computed Mission 12 outputs safely (zero BLIND occupancy labels)."""
    data = {
        "manifest": _read_safe_csv(out_dir / "site_partition_manifest.csv"),
        "ledger_cal": _read_safe_csv(out_dir / "ghost_ledger_cal.csv"),
        "ledger_blind": _read_safe_csv(out_dir / "ghost_ledger_blind.csv"),
        "ssi_cal": _read_safe_csv(out_dir / "sensor_shadow_cal.csv"),
        "ssi_blind": _read_safe_csv(out_dir / "sensor_shadow_blind.csv"),
        "replay_cal": _read_safe_csv(out_dir / "monitoring_replay_cal.csv"),
        "replay_blind": _read_safe_csv(out_dir / "monitoring_replay_blind.csv"),
        "occ_trends": _read_safe_csv(out_dir / "regional_occupancy_trends.csv"),
        "dyn_params": _read_safe_csv(out_dir / "dynamic_model_parameters.csv"),
        "local_disapp": _read_safe_csv(out_dir / "local_disappearance_estimates.csv"),
        "exp_plan": _read_safe_csv(out_dir / "ghost_expedition_plan.csv"),
        "exp_scores": _read_safe_csv(out_dir / "ghost_expedition_site_scores.csv"),
        "exp_sens": _read_safe_csv(out_dir / "ghost_expedition_sensitivity.csv"),
        "exp_comp": _read_safe_csv(out_dir / "ghost_expedition_baseline_comparison.csv"),
    }
    # Strict CAL/BLIND disjointness invariant
    cal_ids = set(data["manifest"][data["manifest"]["partition"] == "CAL"]["site_id"])
    blind_ids = set(data["manifest"][data["manifest"]["partition"] == "BLIND"]["site_id"])
    assert len(cal_ids) == 60 and len(blind_ids) == 60 and not (cal_ids & blind_ids)
    assert set(data["ledger_cal"]["site_id"]) == cal_ids
    assert set(data["ledger_blind"]["site_id"]) == blind_ids
    assert set(data["ssi_cal"]["site_id"]) == cal_ids
    assert set(data["ssi_blind"]["site_id"]) == blind_ids
    return data


@st.cache_data(show_spinner=False)
def _cached_load(out_dir_str: str) -> dict[str, pd.DataFrame]:
    return load_ghost_platform_data(Path(out_dir_str))


def _kpi_card(label: str, value: str) -> str:
    return f'<div class="aranya-kpi"><div class="lbl">{label}</div><div class="val">{value}</div></div>'


def _style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=PALETTE["card"],
        plot_bgcolor=PALETTE["card"],
        font=dict(color=PALETTE["ink"], size=12),
        margin=dict(l=40, r=20, t=42, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#E9EDE6", zeroline=False)
    fig.update_yaxes(gridcolor="#E9EDE6", zeroline=False)
    return fig


def _filter_df(
    df: pd.DataFrame,
    region: str,
    species: str,
    wave: str,
    site_query: str,
    status: str | None = None,
) -> pd.DataFrame:
    out = df
    if region != "All" and "region" in out.columns:
        out = out[out["region"] == region]
    if species != "All" and "species_id" in out.columns:
        out = out[out["species_id"] == species]
    if wave != "All" and "wave" in out.columns:
        out = out[out["wave"] == wave]
    if site_query.strip() and "site_id" in out.columns:
        q = site_query.strip().upper()
        out = out[out["site_id"].str.upper().str.contains(q, na=False)]
    if status and status != "All" and "ecological_status" in out.columns:
        out = out[out["ecological_status"] == status]
    return out


def _render_executive(data: dict[str, pd.DataFrame]) -> None:
    st.subheader("A. Executive Dashboard — Mission 12 Overview")
    n_sites = int(data["manifest"]["site_id"].nunique())
    n_cal = int((data["manifest"]["partition"] == "CAL").sum())
    n_blind = int((data["manifest"]["partition"] == "BLIND").sum())
    n_ledger = len(data["ledger_cal"]) + len(data["ledger_blind"])
    n_ssi = len(data["ssi_cal"]) + len(data["ssi_blind"])
    n_regions = int(data["ledger_cal"]["region"].nunique())
    n_species = int(data["ledger_cal"]["species_id"].nunique())
    n_waves = int(data["ledger_cal"]["wave"].nunique())

    cols1 = st.columns(5)
    for c, (lbl, val) in zip(
        cols1,
        [
            ("Monitored Sites", f"{n_sites}"),
            ("Regions", f"{n_regions}"),
            ("Species", f"{n_species}"),
            ("Survey Waves", f"{n_waves}"),
            ("Field Resource Budget", "30 units"),
        ],
    ):
        c.markdown(_kpi_card(lbl, val), unsafe_allow_html=True)

    cols2 = st.columns(4)
    for c, (lbl, val) in zip(
        cols2,
        [
            ("CAL Sites (Validation)", f"{n_cal}"),
            ("BLIND Sites (Inference)", f"{n_blind}"),
            ("Ghost Ledger Records", f"{n_ledger:,}"),
            ("Sensor Shadow Records", f"{n_ssi:,}"),
        ],
    ):
        c.markdown(_kpi_card(lbl, val), unsafe_allow_html=True)

    st.markdown(
        '<div class="aranya-warn"><strong>Offline & Partition Integrity:</strong> '
        "This platform runs 100% offline using pre-computed CSV outputs (Stage 4 HMM, Stage 5.2 B=200 bootstrap, "
        "Stage 6 exact SSI & sensitivity, Stage 7 HiGHS MILP). <strong>Zero BLIND occupancy labels</strong> are loaded. "
        "All Mission 12 detector records carry <code>is_synthetic = True</code>.</div>",
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### CAL Validation Summary (`60` sites)")
        cal_trends = data["occ_trends"][data["occ_trends"]["partition"] == "CAL_OOF"]
        s_w0 = cal_trends[(cal_trends["region"] == "SOUTH") & (cal_trends["wave"] == "W0")].iloc[0]
        s_w3 = cal_trends[(cal_trends["region"] == "SOUTH") & (cal_trends["wave"] == "W3")].iloc[0]
        st.write(
            f"- **Phantom `SOUTH` surge resolved:** Naive `any_report` jumped `{s_w0['any_report_baseline']:.3f} → {s_w3['any_report_baseline']:.3f}`, "
            f"whereas true `CAL` occupancy moved `{s_w0['true_occupancy_rate']:.3f} → {s_w3['true_occupancy_rate']:.3f}` and ARANYA HMM estimated "
            f"`{s_w0['dynamic_fp_p_present']:.3f} → {s_w3['dynamic_fp_p_present']:.3f}`."
        )
        st.write(
            f"- **Development/validation expedition (`CAL`):** `18` sites · `30/30` units · `{data['exp_plan'][data['exp_plan']['partition']=='CAL']['site_eig_current_bits'].sum():.2f}` bits direct `W3` EIG."
        )
        st.write(f"- **Mean `CAL` SSI:** `{data['ssi_cal']['ssi'].mean():.3f}` (`2,400/2,400` exact enumeration).")

    with c_right:
        st.markdown("#### BLIND Operational Inference (`60` sites, Zero Labels Touched)")
        bl_plan = data["exp_plan"][data["exp_plan"]["partition"] == "BLIND"]
        bl_regs = bl_plan["region"].value_counts().to_dict()
        st.write(
            f"- **Operational expedition candidate (`BLIND`):** **`{len(bl_plan)}` sites · `{bl_plan['audit_cost'].sum():.0f}/30` units** "
            f"(`CENTRAL: {bl_regs.get('CENTRAL',0)}`, `NORTH: {bl_regs.get('NORTH',0)}`, `SOUTH: {bl_regs.get('SOUTH',0)}`) · "
            f"**`{bl_plan['site_eig_current_bits'].sum():.2f}` bits** direct `W3` EIG."
        )
        st.write(f"- **Mean `BLIND` SSI:** `{data['ssi_blind']['ssi'].mean():.3f}` (`2,400/2,400` exact enumeration).")
        st.write("- **No hidden-label claims:** `BLIND` accuracy is intentionally unmeasured until competition evaluation.")

    st.markdown(
        "**Core scientific narrative:** Detection ≠ ecological presence. Changing firmware & effort can manufacture "
        "phantom surges (`SOUTH`) or silent blind spots (`NORTH`). ARANYA quantifies uncertainty (`B=200`), maps monitoring "
        "blind spots (`SSI`), tests covariate sensitivity non-causally, and directs a `30`-unit field-verification plan."
    )


def _select_truth_engine_trends(
    occ_trends: pd.DataFrame,
    part_code: str,
    region: str = "All",
    wave: str = "All",
) -> tuple[str, pd.DataFrame]:
    """Return exact partition key and filtered regional occupancy trends (never silently empty)."""
    tr_key = "CAL_OOF" if part_code == "CAL" else "BLIND_ESTIMATE_ONLY"
    tr = occ_trends[occ_trends["partition"] == tr_key].copy()
    if region != "All":
        tr = tr[tr["region"] == region]
    if wave != "All":
        tr = tr[tr["wave"] == wave]
    return tr_key, tr


def _render_truth_engine(
    data: dict[str, pd.DataFrame],
    part_code: str,
    region: str,
    species: str,
    wave: str,
) -> None:
    st.subheader(f"B. Ecological Truth Engine — `{part_code}` Partition")
    st.markdown(
        '<div class="aranya-warn"><strong>Scientific note:</strong> Occupancy is the probability of species presence — '
        "<strong>NOT abundance</strong>. Low estimated presence reflects suspected local loss, <strong>NEVER confirmed extinction</strong>. "
        "<strong>Validation note:</strong> Status thresholds (<code>0.35 / 0.65</code>) are calibrated on <code>CAL_OOF</code> predictions; "
        "<code>BLIND</code> estimates use models trained strictly on <code>CAL</code> (no hidden labels accessed).</div>",
        unsafe_allow_html=True,
    )

    tr_key, tr = _select_truth_engine_trends(data["occ_trends"], part_code, region, wave)
    if tr.empty:
        st.error(f"No regional occupancy trend rows found for partition key `{tr_key}`.")
        return
    st.caption(f"Displaying `{len(tr)}` regional wave rows (`partition = {tr_key}`).")

    fig = go.Figure()
    for reg in sorted(tr["region"].unique()):
        sub = tr[tr["region"] == reg].sort_values("wave")
        col = REGION_COLORS.get(reg, PALETTE["forest"])
        fig.add_trace(
            go.Scatter(
                x=sub["wave"], y=sub["dynamic_fp_p_present"], mode="lines+markers",
                name=f"{reg} — ARANYA HMM", line=dict(color=col, width=2.8),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sub["wave"], y=sub["any_report_baseline"], mode="lines+markers",
                name=f"{reg} — Naive Any-Report", line=dict(color=col, width=1.4, dash="dash"),
            )
        )
        if "ci95_low" in sub.columns and sub["ci95_low"].notna().all():
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([sub["wave"], sub["wave"][::-1]]),
                    y=pd.concat([sub["ci95_high"], sub["ci95_low"][::-1]]),
                    fill="toself", fillcolor="rgba(31,78,61,0.10)", line=dict(width=0),
                    showlegend=False, hoverinfo="skip",
                )
            )
        if part_code == "CAL" and "true_occupancy_rate" in sub.columns and sub["true_occupancy_rate"].notna().all():
            fig.add_trace(
                go.Scatter(
                    x=sub["wave"], y=sub["true_occupancy_rate"], mode="markers",
                    name=f"{reg} — CAL True Occ", marker=dict(symbol="diamond", size=9, color=col),
                )
            )

    fig.update_layout(title=f"Estimated Occupancy vs Naive Detector Baseline ({tr_key})", yaxis_title="Probability", yaxis_range=[0.2, 0.95])
    st.plotly_chart(_style_fig(fig, 380), use_container_width=True)

    # Dynamic parameters & local disappearance estimates
    dp = data["local_disapp"][data["local_disapp"]["partition"] == part_code].copy()
    if region != "All":
        dp = dp[dp["region"] == region]
    if species != "All":
        dp = dp[dp["species_id"] == species]

    if len(dp) > 0:
        fig_hm = px.bar(
            dp.sort_values("mean_p_local_extinction", ascending=False),
            x="species_id", y="mean_p_local_extinction", color="region",
            barmode="group", color_discrete_map=REGION_COLORS,
            title=f"Estimated Wave-to-Wave Local Extinction Probability ({part_code})",
            labels={"mean_p_local_extinction": "P(local extinction)", "species_id": "Species"},
        )
        st.plotly_chart(_style_fig(fig_hm, 320), use_container_width=True)

        st.dataframe(
            dp[["region", "species_id", "mean_p_persist", "mean_p_colonise", "mean_p_local_extinction", "mean_p_present_w1_w3"]].round(4),
            use_container_width=True, hide_index=True,
        )


def _render_ghost_ledger(
    data: dict[str, pd.DataFrame],
    part_code: str,
    region: str,
    species: str,
    wave: str,
    site_query: str,
    status: str,
) -> None:
    st.subheader(f"C. Ghost Ledger — `{part_code}` Partition")
    raw_df = data["ledger_cal"] if part_code == "CAL" else data["ledger_blind"]
    df = _filter_df(raw_df, region, species, wave, site_query, status)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Matching Records", f"{len(df):,} / {len(raw_df):,}"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Mean p_present", f"{df['p_present'].mean():.3f}" if len(df) else "—"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Mean Param SD (B=200)", f"{df['parameter_uncertainty'].mean():.4f}" if len(df) else "—"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Mean Model Sensitivity", f"{df['model_sensitivity'].mean():.4f}" if len(df) else "—"), unsafe_allow_html=True)

    if len(df) == 0:
        st.info("No Ghost Ledger records match the current filters.")
        return

    st_counts = df["ecological_status"].value_counts().reset_index()
    st_counts.columns = ["ecological_status", "count"]
    st_counts["label"] = st_counts["ecological_status"].map(lambda s: STATUS_LABELS.get(s, s))
    fig_st = px.bar(
        st_counts, x="label", y="count", color_discrete_sequence=[PALETTE["forest"]],
        title="Ecological Status Distribution (Filtered)",
        labels={"label": "Status", "count": "Records"},
    )
    st.plotly_chart(_style_fig(fig_st, 280), use_container_width=True)

    st.markdown(
        '<div class="aranya-warn"><strong>Metric &amp; Uncertainty Disclosures (Stage 9 Audit):</strong>'
        "<ul style='margin:0.3rem 0 0 1.1rem;padding:0;'>"
        "<li><strong><code>monitoring_information</code>:</strong> A <em>realised</em> <code>log_likelihood_evidence_contrast</code> "
        "(<code>|log L(z=1|y) − log L(z=0|y)|</code>), <strong>NOT</strong> expected information gain or KL divergence. "
        "False-positive observations can produce large contrasts (<code>CAL</code> mean <code>4.102</code> for <code>ghost_report_suspect</code> "
        "vs <code>2.717</code> for <code>likely_local_loss</code>). Use <strong>Stage 6 exact SSI and MIG</strong> for monitoring-design informativeness.</li>"
        "<li><strong>In-sample vs OOF fit:</strong> <code>CAL</code> observation-model quantities (<code>miss_risk</code>, <code>false_report_risk</code>, "
        "<code>monitoring_information</code>) use <strong>full-CAL fitted models</strong>; <code>BLIND</code> quantities use models trained strictly on <code>CAL</code>.</li>"
        "<li><strong>Bootstrap asymmetry:</strong> <code>CAL</code> bootstrap sites average <strong>~74 OOB draws</strong> (range <code>53–93</code> of <code>B=200</code>); "
        "<code>BLIND</code> estimates use all <strong>200 bootstrap draws</strong>.</li>"
        "<li><strong>Collinearity:</strong> <code>state_uncertainty</code>, <code>parameter_uncertainty</code>, and <code>model_sensitivity</code> are "
        "<strong>strongly correlated</strong> (<code>CAL</code> Spearman <code>ρ = 0.86–0.98</code>; all peak near <code>p ≈ 0.5</code>).</li>"
        "<li><strong>Thresholds &amp; status error:</strong> Classification thresholds (<code>0.35 / 0.65</code>) are calibrated on <code>CAL_OOF</code> predictions (not doubly nested); "
        "<code>ghost_report_suspect</code> retains <strong>~9.5% actual presence</strong> in the <code>CAL</code> reference evaluation — treat as suspects, not confirmed false alarms.</li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )
    st.caption("All detector-derived records carry `is_synthetic = True`.")
    show_cols = [
        "site_id", "region", "species_id", "wave", "ecological_status", "p_present",
        "parameter_uncertainty", "bootstrap_interval_lower", "bootstrap_interval_upper",
        "model_sensitivity", "usable_visits", "valid_positive_reports",
        "estimated_miss_risk", "estimated_false_report_risk", "monitoring_information", "explanation",
    ]
    st.dataframe(df[show_cols].head(250), use_container_width=True, hide_index=True)
    if len(df) > 250:
        st.caption(f"Showing first 250 of {len(df):,} filtered records for offline UI responsiveness.")


def _render_ssi(
    data: dict[str, pd.DataFrame],
    part_code: str,
    region: str,
    species: str,
    wave: str,
    site_query: str,
) -> None:
    st.subheader(f"D. Sensor Shadow Index (SSI) — `{part_code}` Partition")
    st.markdown(
        "**Interpretation:** `SSI` is the exact expected posterior binary entropy (neutral `50:50` prior, `0–1`, "
        "`4,800/4,800` exact `2^K` enumeration). **Higher SSI = greater uncertainty caused by monitoring-design limitations.** "
        "Monitoring Information Gain (`MIG`) = `1 − SSI` bits."
    )
    df = _filter_df(data["ssi_cal"] if part_code == "CAL" else data["ssi_blind"], region, species, wave, site_query)
    if len(df) == 0:
        st.info("No Sensor Shadow records match the current filters.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Mean SSI (0–1)", f"{df['ssi'].mean():.3f}"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Mean MIG (bits)", f"{df['monitoring_info_gain_bits'].mean():.3f}"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Mean Miss Risk", f"{df['miss_risk'].mean():.3f}"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Mean False-Report Risk", f"{df['false_report_risk'].mean():.3f}"), unsafe_allow_html=True)

    c_a, c_b = st.columns(2)
    with c_a:
        rw = df.groupby(["region", "wave"], as_index=False)["ssi"].mean()
        fig_rw = px.line(
            rw, x="wave", y="ssi", color="region", markers=True, color_discrete_map=REGION_COLORS,
            title="Mean SSI by Region & Wave", labels={"ssi": "Mean SSI"},
        )
        fig_rw.update_yaxes(range=[0.0, 1.0])
        st.plotly_chart(_style_fig(fig_rw, 320), use_container_width=True)
    with c_b:
        sp = df.groupby("species_id", as_index=False).agg(ssi=("ssi", "mean"), miss=("miss_risk", "mean"), fp=("false_report_risk", "mean")).sort_values("ssi", ascending=False)
        fig_sp = px.bar(
            sp, x="species_id", y="ssi", color_discrete_sequence=[PALETTE["sage"]],
            title="Mean SSI by Species (Hardest to Observe First)", labels={"ssi": "Mean SSI"},
        )
        fig_sp.update_yaxes(range=[0.0, 1.0])
        st.plotly_chart(_style_fig(fig_sp, 320), use_container_width=True)

    fig_sc = px.scatter(
        df.sample(min(len(df), 400), random_state=42),
        x="miss_risk", y="false_report_risk", color="region", color_discrete_map=REGION_COLORS,
        hover_data=["site_id", "species_id", "wave", "ssi", "n_usable_visits"],
        title="Cumulative Miss Risk vs False-Report Risk (Sample up to 400 filtered cells)",
    )
    st.plotly_chart(_style_fig(fig_sc, 320), use_container_width=True)


def _render_sensitivity(
    data: dict[str, pd.DataFrame],
    part_code: str,
    region: str,
    wave: str,
) -> None:
    st.subheader(f"E. Monitoring-Condition Sensitivity Analysis — `{part_code}` Partition")
    st.markdown(
        '<div class="aranya-warn"><strong>Non-Causal & Frozen Occupancy:</strong> Scenarios A–D evaluate '
        "<strong>model-implied detection-rate sensitivity</strong> holding Stage 4 occupancy posteriors <strong>frozen</strong> "
        "(<code>posterior_recomputed = False</code>, <code>is_causal_estimate = False</code>). "
        "<code>CAL</code> sensitivity curves use <strong>full-CAL fitted</strong> Stage 3 observation models (in-sample for <code>CAL</code>, out-of-sample for <code>BLIND</code>). "
        "Firmware, wave, region, and time of day "
        "remain confounded. Scenario C adjusts continuous <code>effort_ratio</code> on <strong>already-valid visits only</strong> — it does NOT restore zero-effort surveys.</div>",
        unsafe_allow_html=True,
    )
    df = data["replay_cal"] if part_code == "CAL" else data["replay_blind"]
    if region != "All":
        df = df[df["region"] == region]
    if wave != "All":
        df = df[df["wave"] == wave]

    ext = df[df["data_support_status"] != "supported"]
    if len(ext) > 0:
        ext_list = ", ".join(f"{r.region} {r.wave} (Scen {r.scenario_code})" for r in ext.itertuples())
        st.markdown(
            f'<div class="aranya-alert"><strong>Unsupported Extrapolation Warning:</strong> {ext_list} '
            "lack contemporaneous <code>F1</code> overlap (<code>extrapolated_no_f1_overlap_in_wave</code>). "
            "Excluded from validated regional <code>W3 − W0</code> comparisons (<code>N/A (extrapolated)</code>).</div>",
            unsafe_allow_html=True,
        )

    regs = sorted(df["region"].unique())
    for reg in regs:
        sub = df[df["region"] == reg].copy()
        fig = go.Figure()
        sub_d = sub[sub["scenario_code"] == "D"].sort_values("wave")
        fig.add_trace(go.Bar(x=sub_d["wave"], y=sub_d["observed_raw_report_rate"], name="Observed Raw (y)", marker_color="#9AA89F"))
        fig.add_trace(go.Scatter(x=sub_d["wave"], y=sub_d["frozen_stage4_occ_mean"], name="Frozen Stage 4 Occ", mode="lines+markers", line=dict(color=PALETTE["forest_dark"], width=2.4, dash="dot")))
        for code, lbl, col in (
            ("D", "Model-Implied D (Obs)", PALETTE["forest"]),
            ("A", "Scen A (W0 Std)", PALETTE["teal"]),
            ("B", "Scen B (F1 Std*)", PALETTE["rust"]),
            ("C", "Scen C (Valid-Visit Effort)", PALETTE["amber"]),
        ):
            sc = sub[sub["scenario_code"] == code].sort_values("wave")
            fig.add_trace(go.Scatter(x=sc["wave"], y=sc["model_implied_det_rate"], name=lbl, mode="lines+markers", line=dict(color=col, width=2.0)))
        fig.update_layout(
            title=f"{reg} — Raw Reports vs Frozen Occupancy vs Model-Implied Detection Rates",
            yaxis_title="Rate / Probability",
            yaxis_range=list(SENSITIVITY_Y_RANGE),
        )
        st.plotly_chart(_style_fig(fig, 310), use_container_width=True)

    show_cols = [
        "scenario_code", "scenario_name", "region", "wave", "observed_raw_report_rate",
        "frozen_stage4_occ_mean", "model_implied_det_rate", "delta_vs_model_implied_d_pp",
        "data_support_status", "posterior_recomputed", "is_causal_estimate",
    ]
    st.dataframe(df[show_cols], use_container_width=True, hide_index=True)


def _render_expedition(data: dict[str, pd.DataFrame], region: str, site_query: str) -> None:
    st.subheader("F. Ghost Expedition Planner — `30`-Unit Field-Verification Optimisation")
    st.markdown(
        '<div class="aranya-warn"><strong>Official Budget Rule (Alternative Plans — NEVER Combined into 60 Units):</strong> '
        "<strong><code>BLIND</code> (<code>20</code> sites, <code>30/30</code> units, <code>CENTRAL: 5, NORTH: 8, SOUTH: 7</code>)</strong> is the "
        "<strong>operational expedition candidate</strong>. <strong><code>CAL</code> (<code>18</code> sites, <code>30/30</code> units)</strong> is retained strictly "
        "for development/validation comparison. <code>audit_cost</code> (1–5) represents abstract units assuming a single concurrent multi-species visit. "
        "Field accuracy (<code>p_det=0.85, p_fp=0.02, V=3</code>) is an <strong>assumption</strong>, not measured fact.</div>",
        unsafe_allow_html=True,
    )

    tab_bl, tab_cal = st.tabs(["Operational Candidate: BLIND (30 units)", "Validation Comparison: CAL (30 units)"])
    for tab, part in ((tab_bl, "BLIND"), (tab_cal, "CAL")):
        with tab:
            plan = _filter_df(data["exp_plan"][data["exp_plan"]["partition"] == part], region, "All", "All", site_query)
            full_plan = data["exp_plan"][data["exp_plan"]["partition"] == part]
            scores = _filter_df(data["exp_scores"][data["exp_scores"]["partition"] == part], region, "All", "All", site_query)
            comp = data["exp_comp"][data["exp_comp"]["partition"] == part].copy()
            comp["strategy_label"] = comp["strategy"].map(lambda s: STRATEGY_DISPLAY_LABELS.get(str(s), str(s)))
            sens = data["exp_sens"][data["exp_sens"]["partition"] == part]

            reg_c = full_plan["region"].value_counts().to_dict()
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(_kpi_card("Selected Sites", f"{len(full_plan)}"), unsafe_allow_html=True)
            c2.markdown(_kpi_card("Total Cost", f"{full_plan['audit_cost'].sum():.0f} / 30"), unsafe_allow_html=True)
            c3.markdown(_kpi_card("C / N / S Split", f"{reg_c.get('CENTRAL',0)} / {reg_c.get('NORTH',0)} / {reg_c.get('SOUTH',0)}"), unsafe_allow_html=True)
            c4.markdown(_kpi_card("Direct W3 EIG (bits)", f"{full_plan['site_eig_current_bits'].sum():.2f}"), unsafe_allow_html=True)

            cl, cr = st.columns(2)
            with cl:
                fig_b = px.bar(
                    comp, x="strategy_label", y="total_eig_current_bits", color_discrete_sequence=[PALETTE["forest"]],
                    title=f"{part} — Baseline Comparison (Identical 30-Unit Constraints)",
                    labels={"total_eig_current_bits": "Total Direct W3 EIG (bits)", "strategy_label": "Strategy"},
                )
                st.plotly_chart(_style_fig(fig_b, 310), use_container_width=True)
            with cr:
                if len(scores) == 0:
                    st.info("No expedition sites match the current filters.")
                else:
                    fig_s = px.scatter(
                        scores, x="audit_cost", y="site_eig_current_bits",
                        color="selected_in_baseline_plan", symbol="region",
                        color_discrete_map={True: PALETTE["forest"], False: "#A9B5AE"},
                        hover_data=["site_id", "eig_per_cost_unit", "robustness_tier", "mean_ssi_w3"],
                        title=f"{part} — Site Cost vs Direct W3 EIG",
                    )
                    st.plotly_chart(_style_fig(fig_s, 310), use_container_width=True)

            st.caption(
                "`robust_candidate` reflects selection stability and cost-to-information efficiency across 10 tested scenarios — "
                "**NOT** intrinsic ecological importance, conservation priority, or biological rarity. "
                "Current-day visits cannot directly verify historical `W0–W2` occupancy."
            )
            p_cols = [
                "site_id", "region", "audit_cost", "site_eig_current_bits", "eig_per_cost_unit",
                "site_indirect_loss_ev_bits", "mean_ssi_w3", "robustness_tier",
                "sensitivity_selection_rate", "main_species_of_interest", "explanation",
            ]
            if len(plan) == 0:
                st.info("No expedition sites match the current filters.")
            else:
                st.dataframe(plan[p_cols], use_container_width=True, hide_index=True)

            with st.expander(f"View 10-Scenario Sensitivity Table ({part})"):
                st.dataframe(
                    sens[["sensitivity_scenario", "n_sites_selected", "total_cost", "central_sites", "north_sites", "south_sites", "total_eig_current_bits", "eig_per_cost_unit", "jaccard_vs_baseline_opt"]],
                    use_container_width=True, hide_index=True,
                )


def render_ghost_dashboard(out_dir: Path = GHOST_OUT) -> None:
    st.set_page_config(page_title="ARANYA — Ghost Population Intelligence", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    data = _cached_load(str(out_dir))

    with st.sidebar:
        st.markdown("### ARANYA · Mission 12")
        st.caption("Offline Ecological Intelligence Platform")
        section = st.radio("Section", SECTIONS, index=0)
        st.divider()
        part_choice = st.selectbox("Partition (Strict Isolation)", ["BLIND (Operational)", "CAL (Validation)"], index=0)
        part_code = "BLIND" if part_choice.startswith("BLIND") else "CAL"
        region = st.selectbox("Region", ["All", "CENTRAL", "NORTH", "SOUTH"], index=0)
        species = st.selectbox("Species", ["All"] + sorted(data["ledger_cal"]["species_id"].unique().tolist()), index=0)
        wave = st.selectbox("Wave", ["All", "W0", "W1", "W2", "W3"], index=0)
        status_opts = ["All"] + sorted(data["ledger_cal"]["ecological_status"].unique().tolist())
        status = st.selectbox("Ecological Status (Ledger)", status_opts, index=0)
        site_query = st.text_input("Site Search (e.g., SITE-114)", value="")
        st.divider()
        with st.expander("Scientific Glossary"):
            for term, desc in GLOSSARY.items():
                st.markdown(f"**{term}:** {desc}")

    st.markdown(
        '<div class="aranya-banner">'
        "<h1>ARANYA — Ghost Population Ecological Intelligence Platform</h1>"
        "<p>Mission 12 · Offline-First · Dynamic FP-Aware HMM · B=200 Bootstrap Uncertainty · "
        "Exact Sensor Shadow Index · 30-Unit Field-Verification Optimiser</p></div>",
        unsafe_allow_html=True,
    )

    if section == SECTIONS[0]:
        _render_executive(data)
    elif section == SECTIONS[1]:
        _render_truth_engine(data, part_code, region, species, wave)
    elif section == SECTIONS[2]:
        _render_ghost_ledger(data, part_code, region, species, wave, site_query, status)
    elif section == SECTIONS[3]:
        _render_ssi(data, part_code, region, species, wave, site_query)
    elif section == SECTIONS[4]:
        _render_sensitivity(data, part_code, region, wave)
    else:
        _render_expedition(data, region, site_query)

    st.divider()
    st.caption(
        "ARANYA Mission 12 · Local offline mode (zero cloud calls, zero API keys, zero BLIND labels accessed). "
        "All detector-derived records carry `is_synthetic = True`. Model outputs do not establish causal firmware effects or confirmed extinction."
    )
