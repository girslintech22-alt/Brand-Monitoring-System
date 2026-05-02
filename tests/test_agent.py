from __future__ import annotations

from datetime import datetime, timedelta, timezone

from agent.engine import run_agent
from core.config import MonitoringConfig
from core.schemas import AggregatedMetrics, AnomalySignal, KeywordScore


NOW = datetime(2026, 5, 3, 10, 0, tzinfo=timezone.utc)


def _metrics(
    *,
    mention_count: int,
    average_sentiment: float,
    keywords: tuple[KeywordScore, ...] = (),
) -> AggregatedMetrics:
    return AggregatedMetrics(
        window_start=NOW,
        window_end=NOW + timedelta(hours=1),
        mention_count=mention_count,
        average_sentiment=average_sentiment,
        keywords=keywords,
    )


def test_run_agent_normal_case() -> None:
    metrics = _metrics(mention_count=10, average_sentiment=0.1)

    signal = run_agent(metrics)

    assert isinstance(signal, AnomalySignal)
    assert signal.should_trigger_action is False
    assert signal.severity == "low"
    assert signal.score == 0.0
    assert signal.reason == "normal: no dominant keywords detected."


def test_run_agent_negative_spike_case_uses_keywords_in_reason() -> None:
    metrics = _metrics(
        mention_count=12,
        average_sentiment=-0.7,
        keywords=(
            KeywordScore(term="outage", count=6, sentiment_score=-0.8),
            KeywordScore(term="checkout", count=4, sentiment_score=-0.7),
            KeywordScore(term="support", count=3, sentiment_score=-0.6),
        ),
    )

    signal = run_agent(metrics)

    assert signal.should_trigger_action is True
    assert signal.trend_direction == "decreasing"
    assert signal.severity == "high"
    assert signal.score == 0.88
    assert signal.reason == "negative_spike: driven by keywords outage, checkout, support."


def test_run_agent_ignores_low_volume_negative_noise() -> None:
    metrics = _metrics(mention_count=2, average_sentiment=-1.0)

    signal = run_agent(metrics)

    assert signal.should_trigger_action is False
    assert signal.severity == "low"
    assert signal.score == 0.0
    assert signal.reason.startswith("normal:")


def test_run_agent_severity_scaling_uses_config_thresholds() -> None:
    config = MonitoringConfig(
        brand_name="Acme",
        negative_sentiment_threshold=-0.5,
        minimum_mentions_for_alert=10,
    )
    medium_metrics = _metrics(mention_count=10, average_sentiment=-0.5)
    critical_metrics = _metrics(mention_count=40, average_sentiment=-1.0)

    medium_signal = run_agent(medium_metrics, config=config)
    critical_signal = run_agent(critical_metrics, config=config)

    assert medium_signal.score == 0.775
    assert medium_signal.severity == "high"
    assert critical_signal.score == 1.0
    assert critical_signal.severity == "critical"
