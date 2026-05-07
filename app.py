from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
import streamlit as st


API_URL = os.getenv("BRAND_MONITOR_API_URL", "http://127.0.0.1:8000/analyze")
DEFAULT_LIMIT = 25


@st.cache_data(show_spinner=False)
def fetch_analysis(brand: str, limit: int) -> dict[str, object]:
    payload = json.dumps({"brand": brand, "limit": limit}).encode("utf-8")
    request = Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8") if exc.fp is not None else ""
        try:
            parsed = json.loads(body) if body else {}
        except json.JSONDecodeError:
            parsed = {}
        detail = parsed.get("detail") or parsed.get("summary") or f"API request failed with status {exc.code}."
        return {"status": "error", "detail": detail}
    except (URLError, TimeoutError, json.JSONDecodeError):
        return {"status": "error", "detail": "Unable to reach the analysis API."}


def build_topic_distribution(report: dict[str, object]) -> pd.DataFrame:
    topics = report.get("topics", [])
    if not isinstance(topics, list):
        return pd.DataFrame(columns=["topic", "volume"])
    rows = [
        {"topic": topic.get("name", "Unknown"), "volume": int(topic.get("volume", 0))}
        for topic in topics
        if isinstance(topic, dict)
    ]
    return pd.DataFrame(rows)


def build_sentiment_distribution(report: dict[str, object], mention_count: int) -> pd.DataFrame:
    distribution = report.get("sentiment_distribution")
    if isinstance(distribution, dict):
        rows = [
            {"sentiment": label.title(), "count": int(value)}
            for label, value in distribution.items()
            if isinstance(value, (int, float))
        ]
        return pd.DataFrame(rows)

    positives = report.get("top_positive_keywords", [])
    negatives = report.get("top_negative_keywords", [])
    positive_count = len(positives) if isinstance(positives, list) else 0
    negative_count = len(negatives) if isinstance(negatives, list) else 0
    neutral_count = max(mention_count - positive_count - negative_count, 0)
    return pd.DataFrame(
        [
            {"sentiment": "Positive", "count": positive_count},
            {"sentiment": "Negative", "count": negative_count},
            {"sentiment": "Neutral", "count": neutral_count},
        ]
    )


def build_highlights(report: dict[str, object]) -> list[str]:
    highlights = report.get("highlights")
    if isinstance(highlights, list) and highlights:
        return [str(item) for item in highlights]

    insights = report.get("insights", [])
    if not isinstance(insights, list):
        return []
    return [str(item.get("what_happened", "")) for item in insights if isinstance(item, dict) and item.get("what_happened")]


def build_takeaways(report: dict[str, object]) -> list[str]:
    takeaways = report.get("key_takeaways")
    if isinstance(takeaways, list) and takeaways:
        return [str(item) for item in takeaways]

    insights = report.get("insights", [])
    if not isinstance(insights, list):
        return []
    return [str(item.get("why_it_happened", "")) for item in insights if isinstance(item, dict) and item.get("why_it_happened")]


def build_recommendation(report: dict[str, object]) -> str:
    recommendation = report.get("recommendation")
    if isinstance(recommendation, str) and recommendation.strip():
        return recommendation

    insights = report.get("insights", [])
    if not isinstance(insights, list):
        return "No recommendation available."
    for item in insights:
        if isinstance(item, dict):
            value = item.get("recommendation")
            if isinstance(value, str) and value.strip():
                return value
    return "No recommendation available."


def render_bar_chart(data: pd.DataFrame) -> None:
    if data.empty:
        st.caption("No topic distribution available.")
        return
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("topic:N", title="Topic", sort="-y"),
            y=alt.Y("volume:Q", title="Mentions"),
            color=alt.Color("topic:N", legend=None),
            tooltip=["topic", "volume"],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, use_container_width=True)


def render_pie_chart(data: pd.DataFrame) -> None:
    if data.empty or int(data["count"].sum()) == 0:
        st.caption("No sentiment distribution available.")
        return
    chart = (
        alt.Chart(data)
        .mark_arc(innerRadius=50)
        .encode(
            theta=alt.Theta("count:Q"),
            color=alt.Color("sentiment:N", legend=alt.Legend(title="Sentiment")),
            tooltip=["sentiment", "count"],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, use_container_width=True)


def render_bullets(title: str, items: list[str]) -> None:
    st.subheader(title)
    if not items:
        st.caption("No items available.")
        return
    for item in items:
        st.markdown(f"- {item}")


def render_brand_report(title: str, payload: dict[str, object]) -> None:
    if payload.get("status") == "error":
        st.error(str(payload.get("detail", "Unknown error.")))
        return

    report = payload.get("report", {})
    if not isinstance(report, dict):
        st.error("Report payload is missing.")
        return

    mention_count = int(payload.get("mention_count", report.get("mention_count", 0)) or 0)
    summary = str(report.get("summary", "No summary available."))
    topic_data = build_topic_distribution(report)
    sentiment_data = build_sentiment_distribution(report, mention_count)
    highlights = build_highlights(report)
    takeaways = build_takeaways(report)
    recommendation = build_recommendation(report)

    st.markdown(f"## {title}")
    st.markdown(
        f"""
        <div style="padding: 1rem 0 0.25rem 0;">
            <div style="font-size: 2.1rem; font-weight: 700; line-height: 1.1;">
                {payload.get("query", "Brand Analysis")}
            </div>
            <div style="color: #4b5563; font-size: 1rem; margin-top: 0.4rem;">
                {summary}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(3)
    metric_cols[0].metric("Mentions", mention_count)
    metric_cols[1].metric("Topics", len(topic_data.index))
    metric_cols[2].metric("Status", str(payload.get("status", "unknown")).replace("_", " ").title())

    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.subheader("Topic Distribution")
        render_bar_chart(topic_data)
    with chart_cols[1]:
        st.subheader("Sentiment Distribution")
        render_pie_chart(sentiment_data)

    detail_cols = st.columns(2)
    with detail_cols[0]:
        render_bullets("Highlights", highlights)
    with detail_cols[1]:
        render_bullets("Key Takeaways", takeaways)

    st.subheader("Recommendation")
    st.markdown(
        f"""
        <div style="background-color: #f3f8ff; border: 1px solid #c7dcff; border-radius: 10px; padding: 1rem; margin-top: 0.2rem;">
            <strong>Next step</strong><br/>
            {recommendation}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_comparison(left_payload: dict[str, object], right_payload: dict[str, object]) -> None:
    left_report = left_payload.get("report", {}) if isinstance(left_payload.get("report", {}), dict) else {}
    right_report = right_payload.get("report", {}) if isinstance(right_payload.get("report", {}), dict) else {}

    left_topic = next(iter(left_report.get("topics", []) or []), {})
    right_topic = next(iter(right_report.get("topics", []) or []), {})

    st.subheader("Comparison")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Brand A Mentions", int(left_payload.get("mention_count", 0) or 0))
        st.metric("Brand A Top Topic", str(left_topic.get("name", "N/A")))
    with col2:
        st.metric("Brand B Mentions", int(right_payload.get("mention_count", 0) or 0))
        st.metric("Brand B Top Topic", str(right_topic.get("name", "N/A")))


st.set_page_config(page_title="Brand Intelligence Dashboard", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
    div[data-testid="stMetricValue"] {font-size: 1.7rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Brand Intelligence Dashboard")
st.caption("Analyze a brand and compare conversation patterns across topics, sentiment, and recommendations.")

with st.sidebar:
    st.header("Inputs")
    brand = st.text_input("Primary brand", placeholder="e.g. Acme")
    comparison_brand = st.text_input("Comparison brand (optional)", placeholder="e.g. Contoso")
    limit = st.slider("Mention limit", min_value=5, max_value=80, value=25, step=5)
    analyze = st.button("Analyze", use_container_width=True)
    st.caption(f"API endpoint: {API_URL}")

if analyze:
    if not brand.strip():
        st.warning("Enter a brand to analyze.")
    else:
        with st.spinner("Analyzing brand conversation..."):
            primary_payload = fetch_analysis(brand.strip(), limit)
            comparison_payload = (
                fetch_analysis(comparison_brand.strip(), limit)
                if comparison_brand.strip()
                else None
            )

        if comparison_payload is None:
            render_brand_report("Analysis", primary_payload)
        else:
            left_col, right_col = st.columns(2)
            with left_col:
                render_brand_report("Brand A", primary_payload)
            with right_col:
                render_brand_report("Brand B", comparison_payload)
            render_comparison(primary_payload, comparison_payload)
else:
    st.info("Enter a brand name and run an analysis to see the dashboard.")
