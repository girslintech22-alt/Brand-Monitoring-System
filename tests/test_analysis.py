from __future__ import annotations

from datetime import datetime, timedelta, timezone

from analysis.analyzer import analyze_mentions
from core.schemas import AggregatedMetrics, CleanMention, KeywordScore


NOW = datetime(2026, 5, 3, 10, 0, tzinfo=timezone.utc)


def _clean_mention(external_id: str, text: str, offset_minutes: int = 0) -> CleanMention:
    return CleanMention(
        source="reddit",
        external_id=external_id,
        original_text=text,
        clean_text=text,
        created_at=NOW + timedelta(minutes=offset_minutes),
        url=None,
        metadata={"subreddit": "acme"},
    )


def test_analyze_mentions_computes_count_average_sentiment_and_window() -> None:
    mentions = (
        _clean_mention("1", "acme checkout outage slow", 0),
        _clean_mention("2", "acme checkout smooth fast", 5),
        _clean_mention("3", "acme checkout error", 10),
    )

    metrics = analyze_mentions(mentions)

    assert isinstance(metrics, AggregatedMetrics)
    assert metrics.mention_count == 3
    assert metrics.average_sentiment == -0.3333
    assert metrics.window_start == NOW
    assert metrics.window_end == NOW + timedelta(minutes=10, microseconds=1)


def test_analyze_mentions_extracts_top_keywords_by_frequency_then_alpha() -> None:
    mentions = (
        _clean_mention("1", "acme checkout outage"),
        _clean_mention("2", "acme checkout support"),
        _clean_mention("3", "billing support acme"),
    )

    metrics = analyze_mentions(mentions)

    assert metrics.keywords[:4] == (
        KeywordScore(term="acme", count=3, sentiment_score=-0.3333),
        KeywordScore(term="checkout", count=2, sentiment_score=-0.5),
        KeywordScore(term="support", count=2, sentiment_score=0.0),
        KeywordScore(term="billing", count=1, sentiment_score=0.0),
    )


def test_analyze_mentions_empty_input_returns_neutral_metrics() -> None:
    metrics = analyze_mentions(())

    assert metrics.mention_count == 0
    assert metrics.average_sentiment == 0.0
    assert metrics.keywords == ()
    assert metrics.window_end > metrics.window_start


def test_analyze_mentions_neutral_text_scores_zero() -> None:
    metrics = analyze_mentions((_clean_mention("1", "acme pricing update"),))

    assert metrics.average_sentiment == 0.0
    assert metrics.keywords == (
        KeywordScore(term="acme", count=1, sentiment_score=0.0),
        KeywordScore(term="pricing", count=1, sentiment_score=0.0),
        KeywordScore(term="update", count=1, sentiment_score=0.0),
    )


def test_analyze_mentions_limits_keywords_to_eight() -> None:
    metrics = analyze_mentions(
        (
            _clean_mention(
                "1",
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
            ),
        )
    )

    assert len(metrics.keywords) == 8
