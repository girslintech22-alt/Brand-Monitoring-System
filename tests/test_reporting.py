from __future__ import annotations

from datetime import datetime, timedelta, timezone

from core.schemas import AggregatedMetrics, AnomalySignal, BrandMention, Insight, KeywordScore
from processing.cleaner import clean_mentions
from reporting.formatter import ReportBuilder


NOW = datetime(2026, 5, 7, 10, 0, tzinfo=timezone.utc)


def _mention(index: int) -> BrandMention:
    return BrandMention(
        source="reddit",
        external_id=f"id-{index}",
        text=f"Acme mention {index}",
        created_at=NOW + timedelta(minutes=index),
    )


def _clean_mention(index: int, text: str, *, score: int = 0, comments: int = 0):
    return clean_mentions(
        [
            BrandMention(
                source="reddit",
                external_id=f"id-{index}",
                text=text,
                created_at=NOW + timedelta(minutes=index),
                metadata={"score": score, "num_comments": comments},
            )
        ]
    )[0]


def _metrics(
    *,
    mention_count: int,
    average_sentiment: float,
    keywords: tuple[KeywordScore, ...],
) -> AggregatedMetrics:
    return AggregatedMetrics(
        window_start=NOW,
        window_end=NOW + timedelta(hours=1),
        mention_count=mention_count,
        average_sentiment=average_sentiment,
        keywords=keywords,
    )


def _signal(metrics: AggregatedMetrics, *, should_trigger_action: bool, reason: str) -> AnomalySignal:
    return AnomalySignal(
        trend_direction="decreasing" if should_trigger_action else "stable",
        severity="high" if should_trigger_action else "low",
        should_trigger_action=should_trigger_action,
        score=0.8 if should_trigger_action else 0.0,
        reason=reason,
        metrics=metrics,
    )


def test_report_builder_large_input_returns_small_output() -> None:
    report = ReportBuilder().run(
        query="acme",
        mentions=tuple(_mention(index) for index in range(25)),
        processed_mentions=(
            _clean_mention(1, "Acme checkout order flow is confusing and slow", score=12, comments=5),
            _clean_mention(2, "Acme checkout order issue blocks purchase today", score=8, comments=4),
        ),
        insights=(
            Insight(
                what_happened="Negative sentiment crossed the alert threshold.",
                why_it_happened="negative_spike: driven by keywords outage.",
                recommendation="Prepare a response plan.",
                severity="high",
            ),
        ),
        status="ok",
        errors=(),
        metrics=_metrics(
            mention_count=25,
            average_sentiment=-0.7,
            keywords=(
                KeywordScore(term="support", count=8, sentiment_score=0.2),
                KeywordScore(term="outage", count=12, sentiment_score=-0.8),
                KeywordScore(term="checkout", count=9, sentiment_score=-0.6),
            ),
        ),
        signal=_signal(
            _metrics(
                mention_count=25,
                average_sentiment=-0.7,
                keywords=(
                    KeywordScore(term="support", count=8, sentiment_score=0.2),
                    KeywordScore(term="outage", count=12, sentiment_score=-0.8),
                    KeywordScore(term="checkout", count=9, sentiment_score=-0.6),
                ),
            ),
            should_trigger_action=True,
            reason="negative_spike: driven by keywords outage, checkout.",
        ),
    )

    assert "mentions" not in report
    assert report["mention_count"] == 25
    assert report["topics"][0]["name"] == "buying"
    assert len(report["top_negative_keywords"]) == 2
    assert report["top_negative_keywords"][0]["term"] == "outage"


def test_report_builder_no_mentions_returns_clean_response() -> None:
    report = ReportBuilder().run(
        query="acme",
        mentions=(),
        processed_mentions=(),
        insights=(),
        status="no_mentions",
        errors=(),
        metrics=None,
        signal=None,
    )

    assert report["summary"] == "No recent brand mentions were found for this query."
    assert report["mention_count"] == 0
    assert report["top_positive_keywords"] == []
    assert report["top_negative_keywords"] == []
    assert report["insights"] == []


def test_report_builder_mixed_sentiment_returns_meaningful_summary() -> None:
    metrics = _metrics(
        mention_count=6,
        average_sentiment=0.1,
        keywords=(
            KeywordScore(term="delivery", count=3, sentiment_score=-0.4),
            KeywordScore(term="support", count=2, sentiment_score=0.5),
            KeywordScore(term="pricing", count=2, sentiment_score=0.0),
        ),
    )
    report = ReportBuilder().run(
        query="acme",
        mentions=tuple(_mention(index) for index in range(6)),
        processed_mentions=(
            _clean_mention(1, "Should I buy these Acme shoes if I need better sizing for daily wear", score=10, comments=4),
            _clean_mention(2, "Comparing Acme with Brooks because the fit feels tight and expensive", score=9, comments=2),
            _clean_mention(3, "Acme running shoes feel comfortable during training runs", score=6, comments=1),
        ),
        insights=(
            Insight(
                what_happened="Brand conversation is within normal bounds.",
                why_it_happened="normal: driven by keywords delivery, support, pricing.",
                recommendation="Continue monitoring; no immediate action is required.",
                severity="low",
            ),
        ),
        status="ok",
        errors=(),
        metrics=metrics,
        signal=_signal(metrics, should_trigger_action=False, reason="normal: driven by keywords delivery, support, pricing."),
    )

    assert report["summary"] == (
        "Users are actively making purchase decisions and comparing options, with the strongest questions around fit and price. "
        "Sentiment stays mostly mixed."
    )
    assert report["topics"] == [
        {
            "name": "fit",
            "volume": 2,
            "examples": [
                "should i buy these acme shoes if i need better sizing for daily wear",
                "comparing acme with brooks because the fit feels tight and expensive",
            ],
        },
        {
            "name": "buying",
            "volume": 1,
            "examples": ["should i buy these acme shoes if i need better sizing for daily wear"],
        },
        {
            "name": "comparison",
            "volume": 1,
            "examples": ["comparing acme with brooks because the fit feels tight and expensive"],
        },
        {
            "name": "price",
            "volume": 1,
            "examples": ["comparing acme with brooks because the fit feels tight and expensive"],
        },
        {
            "name": "comfort",
            "volume": 1,
            "examples": ["acme running shoes feel comfortable during training runs"],
        },
        {
            "name": "performance",
            "volume": 1,
            "examples": ["acme running shoes feel comfortable during training runs"],
        },
    ]
    assert report["top_positive_keywords"] == [
        {"term": "support", "count": 2, "sentiment_score": 0.5}
    ]
    assert report["top_negative_keywords"] == [
        {"term": "delivery", "count": 3, "sentiment_score": -0.4}
    ]


def test_report_builder_empty_processed_mentions_returns_valid_topic_structure() -> None:
    report = ReportBuilder().run(
        query="acme",
        mentions=tuple(_mention(index) for index in range(2)),
        processed_mentions=(),
        insights=(),
        status="ok",
        errors=(),
        metrics=None,
        signal=None,
    )

    assert report["summary"] == "Collected 2 mention(s) for this query."
    assert report["topics"] == []


def test_report_builder_summary_stays_within_three_lines() -> None:
    metrics = _metrics(
        mention_count=8,
        average_sentiment=0.3,
        keywords=(
            KeywordScore(term="fit", count=3, sentiment_score=0.1),
            KeywordScore(term="price", count=2, sentiment_score=-0.1),
        ),
    )
    report = ReportBuilder().run(
        query="acme",
        mentions=tuple(_mention(index) for index in range(8)),
        processed_mentions=(
            _clean_mention(1, "Should I buy Acme if I need wide fit for running", score=10, comments=4),
            _clean_mention(2, "Comparing Acme with Saucony because the price feels steep", score=9, comments=2),
        ),
        insights=(),
        status="ok",
        errors=(),
        metrics=metrics,
        signal=_signal(metrics, should_trigger_action=False, reason="normal"),
    )

    assert len(report["summary"].splitlines()) <= 3
