"""Deterministic agent decision engine."""

from __future__ import annotations

from core.config import MonitoringConfig
from core.schemas import AggregatedMetrics, AnomalySignal, KeywordScore, Severity

_DEFAULT_CONFIG = MonitoringConfig(brand_name="brand")


def run_agent(
    metrics: AggregatedMetrics,
    config: MonitoringConfig = _DEFAULT_CONFIG,
) -> AnomalySignal:
    """Classify aggregate metrics and return an actionable decision signal."""

    severity_score = _severity_score(metrics, config)
    is_negative_spike = (
        metrics.mention_count >= config.minimum_mentions_for_alert
        and metrics.average_sentiment <= config.negative_sentiment_threshold
    )

    if not is_negative_spike:
        return AnomalySignal(
            trend_direction="stable",
            severity="low",
            should_trigger_action=False,
            score=0.0,
            reason=_reason("normal", metrics.keywords),
            metrics=metrics,
        )

    return AnomalySignal(
        trend_direction="decreasing",
        severity=_severity_label(severity_score),
        should_trigger_action=True,
        score=severity_score,
        reason=_reason("negative_spike", metrics.keywords),
        metrics=metrics,
    )


def _severity_score(metrics: AggregatedMetrics, config: MonitoringConfig) -> float:
    if metrics.mention_count < config.minimum_mentions_for_alert:
        return 0.0

    sentiment_pressure = min(
        1.0,
        abs(metrics.average_sentiment) / abs(config.negative_sentiment_threshold),
    )
    volume_pressure = min(
        1.0,
        metrics.mention_count / (config.minimum_mentions_for_alert * 4),
    )
    return round((sentiment_pressure * 0.7) + (volume_pressure * 0.3), 4)


def _severity_label(score: float) -> Severity:
    if score >= 0.9:
        return "critical"
    if score >= 0.65:
        return "high"
    if score >= 0.35:
        return "medium"
    return "low"


def _reason(state: str, keywords: tuple[KeywordScore, ...]) -> str:
    top_terms = [keyword.term for keyword in keywords[:3]]
    if top_terms:
        return f"{state}: driven by keywords {', '.join(top_terms)}."
    return f"{state}: no dominant keywords detected."
