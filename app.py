"""
InsightStream — AI-native business intelligence.
Landing → Context Portal → Persona-driven dashboard with Plotly and AI narrative.
"""

from __future__ import annotations

import os
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai_engine import generate_dashboard_spec
from processor import (
    collect_for_ui,
    get_aggregated_for_chart,
    get_smart_summary,
    smart_summary_to_text,
    load_dataset,
    compute_metric,
)

# ─── Session state keys ───
KEY_DATA_PATH = "insightstream_data_path"
KEY_DF = "insightstream_df"
KEY_SMART_SUMMARY = "insightstream_smart_summary"
KEY_ROLE = "insightstream_role"
KEY_GOAL = "insightstream_goal"
KEY_SPEC = "insightstream_spec"
KEY_NARRATIVE = "insightstream_narrative"
KEY_DISCOVERY_DONE = "insightstream_discovery_done"

MAX_ROWS_UI = 100_000


def init_session_state():
    if KEY_DF not in st.session_state:
        st.session_state[KEY_DF] = None
    if KEY_SMART_SUMMARY not in st.session_state:
        st.session_state[KEY_SMART_SUMMARY] = None
    if KEY_SPEC not in st.session_state:
        st.session_state[KEY_SPEC] = None
    if KEY_NARRATIVE not in st.session_state:
        st.session_state[KEY_NARRATIVE] = None
    if KEY_DISCOVERY_DONE not in st.session_state:
        st.session_state[KEY_DISCOVERY_DONE] = False


def data_privacy_disclaimer():
    st.info(
        "**Data privacy:** Your data is processed locally. Only schema metadata (column names, "
        "types, 3 sample rows, and null counts) is sent to the AI to design the dashboard. "
        "No full dataset is ever uploaded."
    )


def landing():
    st.title("InsightStream")
    st.markdown("Transform your data into **persona-driven dashboards** with AI.")
    data_privacy_disclaimer()

    st.subheader("Upload your data")
    accepted = [".csv", ".parquet", ".pq"]
    uploaded = st.file_uploader(
        "Drag and drop CSV or Parquet (up to 1GB supported)",
        type=[s.lstrip(".") for s in accepted],
        key="upload",
    )
    if uploaded:
        path = Path(uploaded.name)
        suffix = path.suffix.lower()
        if suffix not in (".csv", ".parquet", ".pq"):
            st.error("Please upload a CSV or Parquet file.")
            return
        # Save to temp so we can use path-based lazy load
        save_path = Path("/tmp") / f"insightstream_{uploaded.name}"
        save_path.write_bytes(uploaded.getvalue())
        st.session_state[KEY_DATA_PATH] = str(save_path)
        st.session_state[KEY_DISCOVERY_DONE] = False
        st.session_state[KEY_SPEC] = None
        st.session_state[KEY_DF] = None
        st.session_state[KEY_SMART_SUMMARY] = None
        st.success(f"Loaded **{uploaded.name}**. Go to the Context Portal below.")
        st.rerun()
    return None


def context_portal():
    data_path = st.session_state.get(KEY_DATA_PATH)
    if not data_path or not Path(data_path).exists():
        return False

    st.subheader("Context Portal")
    st.markdown("**Who is viewing this?** (e.g. Sales Lead, CFO, Product Manager)")
    role = st.text_input("Role", value=st.session_state.get(KEY_ROLE, ""), key="role")
    st.markdown("**What is the critical question you need answered?**")
    goal = st.text_area("Goal", value=st.session_state.get(KEY_GOAL, ""), key="goal")

    st.session_state[KEY_ROLE] = role
    st.session_state[KEY_GOAL] = goal

    if st.button("Generate dashboard"):
        if not role.strip() or not goal.strip():
            st.warning("Please fill in both Role and Goal.")
            return True
        with st.spinner("Preparing Smart Summary…"):
            if KEY_SMART_SUMMARY not in st.session_state or st.session_state[KEY_SMART_SUMMARY] is None:
                st.session_state[KEY_SMART_SUMMARY] = get_smart_summary(data_path)
        with st.spinner("AI is designing your dashboard…"):
            summary_text = smart_summary_to_text(st.session_state[KEY_SMART_SUMMARY])
            spec = generate_dashboard_spec(summary_text, role.strip(), goal.strip())
            st.session_state[KEY_SPEC] = spec
            st.session_state[KEY_DISCOVERY_DONE] = True
        lf = load_dataset(data_path)
        st.session_state[KEY_DF] = collect_for_ui(lf, max_rows=MAX_ROWS_UI)
        st.rerun()
    return True


def render_metric_cards(df, spec):
    cards = spec.get("summary_metric_cards") or []
    if not cards:
        return
    cols = st.columns(min(len(cards), 4))
    for i, card in enumerate(cards[:4]):
        label = card.get("label") or "Metric"
        column = card.get("column") or ""
        op = card.get("op") or "count"
        value = compute_metric(df, column, op)
        with cols[i]:
            st.metric(label=label, value=f"{value:,.0f}" if isinstance(value, float) else f"{value:,}")


def _safe_agg_for_chart(df, chart_spec):
    x = chart_spec.get("x")
    y = chart_spec.get("y")
    chart_type = (chart_spec.get("type") or "bar").lower()
    agg = "count"
    if y and chart_type != "pie":
        agg = "sum"  # can be overridden by spec later if we add "agg" to schema
    return get_aggregated_for_chart(df, x=x, y=y, agg=agg)


def render_chart(df, chart_spec, columns):
    chart_type = (chart_spec.get("type") or "bar").lower()
    title = chart_spec.get("title") or "Chart"
    x = chart_spec.get("x")
    y = chart_spec.get("y")
    desc = chart_spec.get("description") or ""

    if not x and not y:
        st.warning(f"Chart «{title}» has no x/y columns; skipping.")
        return

    x = x if x in columns else (columns[0] if columns else None)
    y = y if y in columns else (columns[1] if len(columns) > 1 else None)

    agg_df = _safe_agg_for_chart(df, chart_spec)
    if agg_df.is_empty():
        st.caption(f"*{title}* — No data after aggregation.")
        return

    # Determine plot columns: for bar/line/pie we need x + value column
    value_col = "value" if "value" in agg_df.columns else "count"
    x_col = x if x and x in agg_df.columns else agg_df.columns[0]
    y_col = value_col if value_col in agg_df.columns else (y if y and y in agg_df.columns else agg_df.columns[-1])

    try:
        if chart_type == "bar":
            fig = px.bar(agg_df.to_pandas(), x=x_col, y=y_col, title=title)
        elif chart_type == "line":
            fig = px.line(agg_df.to_pandas(), x=x_col, y=y_col, title=title)
        elif chart_type == "scatter":
            fig = px.scatter(agg_df.to_pandas(), x=x_col, y=y_col, title=title)
        elif chart_type == "pie":
            fig = px.pie(agg_df.to_pandas(), names=x_col, values=y_col, title=title)
        else:
            fig = px.bar(agg_df.to_pandas(), x=x_col, y=y_col, title=title)
        fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=320)
        if desc:
            st.caption(desc)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.caption(f"*{title}* — Could not render: {e}")


def ai_narrative_section(spec, df):
    st.subheader("AI Narrative")
    cards = spec.get("summary_metric_cards") or []
    charts = spec.get("charts") or []
    metrics_text = []
    for c in cards:
        val = compute_metric(df, c.get("column", ""), c.get("op", "count"))
        metrics_text.append(f"**{c.get('label', 'Metric')}**: {val:,.0f}" if isinstance(val, float) else f"**{c.get('label', 'Metric')}**: {val:,}")
    narrative = " ".join(metrics_text)
    for ch in charts:
        narrative += f" {ch.get('title', '')}: {ch.get('description', '')}"
    if not narrative.strip():
        narrative = "Upload data and set your role and goal to see an AI-generated narrative here."
    st.markdown(narrative)


def dashboard():
    spec = st.session_state.get(KEY_SPEC)
    df = st.session_state.get(KEY_DF)
    if spec is None or df is None:
        st.info("Complete the Context Portal and click **Generate dashboard** to see the dashboard.")
        return

    title = spec.get("dashboard_title") or "InsightStream Dashboard"
    st.title(title)
    data_privacy_disclaimer()
    columns = df.columns

    # Top row: Big number metric cards
    render_metric_cards(df, spec)

    st.divider()
    # Middle: grid of Plotly charts
    charts = spec.get("charts") or []
    if charts:
        for i in range(0, len(charts), 2):
            row_cols = st.columns(2)
            for j, col in enumerate(row_cols):
                idx = i + j
                if idx < len(charts):
                    with col:
                        render_chart(df, charts[idx], columns)

    st.divider()
    # Bottom: AI Narrative
    ai_narrative_section(spec, df)

    st.subheader("Suggested questions")
    for q in spec.get("suggested_questions") or []:
        st.markdown(f"- {q}")


def main():
    st.set_page_config(page_title="InsightStream", layout="wide", initial_sidebar_state="collapsed")
    init_session_state()

    if not st.session_state.get(KEY_DATA_PATH):
        landing()
        return

    # Option to upload a different file
    with st.sidebar:
        if st.button("Upload a different file"):
            for key in [KEY_DATA_PATH, KEY_DF, KEY_SMART_SUMMARY, KEY_SPEC, KEY_NARRATIVE, KEY_DISCOVERY_DONE]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

    context_portal()
    if st.session_state.get(KEY_DISCOVERY_DONE):
        dashboard()
    else:
        st.info("Set your **Role** and **Goal** above and click **Generate dashboard** to continue.")


if __name__ == "__main__":
    main()
