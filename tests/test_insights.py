from __future__ import annotations

from datetime import datetime, timedelta, timezone

from core.schemas import AggregatedMetrics, AnomalySignal, Insight, KeywordScore
from insights.generator import generate_insights


NOW = datetime(2026, 5, 3, 10, 0, tzinfo=timezone.utc)


def _metrics(
    *,
    mention_count: int = 10,
    average_sentiment: float = 0.0,
    keywords: tuple[KeywordScore, ...] = (),
) -> AggregatedMetrics:
    return AggregatedMetrics(
        window_start=NOW,
        window_end=NOW + timedelta(hours=1),
        mention_count=mention_count,
        average_sentiment=average_sentiment,
        keywords=keywords,
    )


def _signal(
    *,
    should_trigger_action: bool,
    severity: str,
    reason: str,
    metrics: AggregatedMetrics | None = None,
) -> AnomalySignal:
    return AnomalySignal(
        trend_direction="decreasing" if should_trigger_action else "stable",
        severity=severity,
        should_trigger_action=should_trigger_action,
        score=0.8 if should_trigger_action else 0.0,
        reason=reason,
        metrics=metrics or _metrics(),
    )


def test_generate_insights_normal_signal_returns_neutral_insight() -> None:
    signal = _signal(
        should_trigger_action=False,
        severity="low",
        reason="normal: no dominant keywords detected.",
    )

    insights = generate_insights(signal)

    assert insights == (
        Insight(
            what_happened="Brand conversation is within normal bounds.",
            why_it_happened="normal: no dominant keywords detected.",
            recommendation="Continue monitoring; no immediate action is required.",
            severity="low",
            supporting_keywords=(),
        ),
    )


def test_generate_insights_negative_spike_returns_actionable_insight() -> None:
    keywords = (
        KeywordScore(term="outage", count=8, sentiment_score=-0.9),
        KeywordScore(term="checkout", count=5, sentiment_score=-0.7),
        KeywordScore(term="support", count=4, sentiment_score=-0.6),
    )
    signal = _signal(
        should_trigger_action=True,
        severity="high",
        reason="negative_spike: driven by keywords outage, checkout, support.",
        metrics=_metrics(mention_count=18, average_sentiment=-0.8, keywords=keywords),
    )

    insights = generate_insights(signal)

    assert len(insights) == 1
    insight = insights[0]
    assert insight.what_happened == "Negative sentiment crossed the alert threshold."
    assert insight.why_it_happened == (
        "negative_spike: driven by keywords outage, checkout, support. "
        "Top themes: outage, checkout, support."
    )
    assert insight.recommendation == (
        "Prepare a response plan and route the top complaint themes to the owning team."
    )
    assert insight.severity == "high"
    assert insight.supporting_keywords == keywords


def test_generate_insights_low_severity_returns_minimal_action() -> None:
    signal = _signal(
        should_trigger_action=True,
        severity="low",
        reason="negative_spike: driven by keywords pricing.",
        metrics=_metrics(
            mention_count=5,
            average_sentiment=-0.4,
            keywords=(KeywordScore(term="pricing", count=3, sentiment_score=-0.4),),
        ),
    )

    insights = generate_insights(signal)

    assert insights[0].severity == "low"
    assert insights[0].recommendation == (
        "Review recent mentions and watch for continued negative movement."
    )
    assert insights[0].supporting_keywords == (
        KeywordScore(term="pricing", count=3, sentiment_score=-0.4),
    )
