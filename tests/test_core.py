from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core import (
    AggregatedMetrics,
    AnomalySignal,
    BrandMention,
    CleanMention,
    Insight,
    KeywordScore,
    MonitoringConfig,
    SentimentResult,
    get_logger,
)


NOW = datetime(2026, 5, 3, 10, 0, tzinfo=timezone.utc)


def test_monitoring_config_strips_brand_and_sets_defaults() -> None:
    config = MonitoringConfig(brand_name="  Acme  ")

    assert config.brand_name == "Acme"
    assert config.minimum_mentions_for_alert == 5


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("brand_name", " "),
        ("negative_sentiment_threshold", 0.2),
        ("volume_spike_multiplier", 1.0),
        ("velocity_threshold", -0.1),
        ("minimum_mentions_for_alert", 0),
        ("max_keywords", 0),
    ],
)
def test_monitoring_config_rejects_invalid_values(field: str, value: object) -> None:
    kwargs = {"brand_name": "Acme", field: value}

    with pytest.raises(ValueError):
        MonitoringConfig(**kwargs)


def test_brand_mention_normalizes_created_at_to_utc() -> None:
    created_at = datetime(2026, 5, 3, 15, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))

    mention = BrandMention(
        source="reddit",
        external_id="abc123",
        text="Acme support is slow today",
        created_at=created_at,
    )

    assert mention.created_at == NOW


def test_brand_mention_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="text"):
        BrandMention(source="reddit", external_id="abc123", text=" ", created_at=NOW)


def test_brand_mention_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        BrandMention(
            source="reddit",
            external_id="abc123",
            text="Acme mention",
            created_at=datetime(2026, 5, 3, 10, 0),
        )


def test_clean_mention_requires_clean_text() -> None:
    with pytest.raises(ValueError, match="clean_text"):
        CleanMention(
            source="news",
            external_id="story-1",
            original_text="Acme outage update",
            clean_text=" ",
            created_at=NOW,
        )


def test_sentiment_result_accepts_valid_score_and_confidence() -> None:
    result = SentimentResult(
        mention_id="abc123",
        score=-0.72,
        label="negative",
        confidence=0.91,
    )

    assert result.label == "negative"


@pytest.mark.parametrize(
    ("score", "confidence"),
    [(-1.01, 0.5), (1.01, 0.5), (0.1, -0.01), (0.1, 1.01)],
)
def test_sentiment_result_rejects_out_of_range_values(
    score: float, confidence: float
) -> None:
    with pytest.raises(ValueError):
        SentimentResult(
            mention_id="abc123",
            score=score,
            label="neutral",
            confidence=confidence,
        )


def test_keyword_score_rejects_noisy_empty_terms_and_invalid_counts() -> None:
    with pytest.raises(ValueError, match="term"):
        KeywordScore(term=" ", count=2, sentiment_score=-0.4)

    with pytest.raises(ValueError, match="count"):
        KeywordScore(term="billing", count=0, sentiment_score=-0.4)


def test_aggregated_metrics_requires_valid_window_and_sentiment() -> None:
    keyword = KeywordScore(term="outage", count=4, sentiment_score=-0.8)

    metrics = AggregatedMetrics(
        window_start=NOW,
        window_end=NOW + timedelta(hours=1),
        mention_count=12,
        average_sentiment=-0.55,
        keywords=(keyword,),
    )

    assert metrics.keywords == (keyword,)


def test_aggregated_metrics_rejects_invalid_window() -> None:
    with pytest.raises(ValueError, match="window_end"):
        AggregatedMetrics(
            window_start=NOW,
            window_end=NOW,
            mention_count=0,
            average_sentiment=0.0,
        )


def test_anomaly_signal_and_insight_require_human_readable_reasons() -> None:
    metrics = AggregatedMetrics(
        window_start=NOW,
        window_end=NOW + timedelta(hours=1),
        mention_count=8,
        average_sentiment=-0.6,
    )

    signal = AnomalySignal(
        trend_direction="increasing",
        severity="high",
        should_trigger_action=True,
        score=2.4,
        reason="Negative support complaints increased quickly.",
        metrics=metrics,
    )
    insight = Insight(
        what_happened="Negative sentiment increased in the last hour.",
        why_it_happened="Support delays are the dominant theme.",
        recommendation="Publish a support status update and route complaints to support leads.",
        severity=signal.severity,
    )

    assert insight.severity == "high"


def test_get_logger_does_not_duplicate_handlers() -> None:
    logger = get_logger("brand_monitoring.tests")
    initial_count = len(logger.handlers)

    same_logger = get_logger("brand_monitoring.tests")

    assert same_logger is logger
    assert len(same_logger.handlers) == initial_count
