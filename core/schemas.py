"""Dataclass schemas that define module boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

SentimentLabel = Literal["positive", "neutral", "negative"]
Severity = Literal["low", "medium", "high", "critical"]
TrendDirection = Literal["increasing", "decreasing", "stable"]


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty")
    return normalized


def _ensure_timezone(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class BrandMention:
    """Raw mention collected by ingestion adapters."""

    source: str
    external_id: str
    text: str
    created_at: datetime
    url: str | None = None
    author: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", _require_non_empty(self.source, "source"))
        object.__setattr__(
            self, "external_id", _require_non_empty(self.external_id, "external_id")
        )
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(
            self, "created_at", _ensure_timezone(self.created_at, "created_at")
        )


@dataclass(frozen=True)
class CleanMention:
    """Normalized mention emitted by processing."""

    source: str
    external_id: str
    original_text: str
    clean_text: str
    created_at: datetime
    url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", _require_non_empty(self.source, "source"))
        object.__setattr__(
            self, "external_id", _require_non_empty(self.external_id, "external_id")
        )
        object.__setattr__(
            self, "original_text", _require_non_empty(self.original_text, "original_text")
        )
        object.__setattr__(
            self, "clean_text", _require_non_empty(self.clean_text, "clean_text")
        )
        object.__setattr__(
            self, "created_at", _ensure_timezone(self.created_at, "created_at")
        )


@dataclass(frozen=True)
class SentimentResult:
    """Sentiment score for a processed mention."""

    mention_id: str
    score: float
    label: SentimentLabel
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "mention_id", _require_non_empty(self.mention_id, "mention_id")
        )
        if not -1.0 <= self.score <= 1.0:
            raise ValueError("score must be between -1.0 and 1.0")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")


@dataclass(frozen=True)
class KeywordScore:
    """Ranked keyword or theme extracted from analyzed mentions."""

    term: str
    count: int
    sentiment_score: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "term", _require_non_empty(self.term, "term"))
        if self.count < 1:
            raise ValueError("count must be at least 1")
        if not -1.0 <= self.sentiment_score <= 1.0:
            raise ValueError("sentiment_score must be between -1.0 and 1.0")


@dataclass(frozen=True)
class AggregatedMetrics:
    """Time-window metrics produced by analysis."""

    window_start: datetime
    window_end: datetime
    mention_count: int
    average_sentiment: float
    keywords: tuple[KeywordScore, ...] = ()

    def __post_init__(self) -> None:
        start = _ensure_timezone(self.window_start, "window_start")
        end = _ensure_timezone(self.window_end, "window_end")
        if end <= start:
            raise ValueError("window_end must be after window_start")
        if self.mention_count < 0:
            raise ValueError("mention_count must be non-negative")
        if not -1.0 <= self.average_sentiment <= 1.0:
            raise ValueError("average_sentiment must be between -1.0 and 1.0")
        object.__setattr__(self, "window_start", start)
        object.__setattr__(self, "window_end", end)


@dataclass(frozen=True)
class AnomalySignal:
    """Decision signal emitted by the agent."""

    trend_direction: TrendDirection
    severity: Severity
    should_trigger_action: bool
    score: float
    reason: str
    metrics: AggregatedMetrics

    def __post_init__(self) -> None:
        if self.score < 0.0:
            raise ValueError("score must be non-negative")
        object.__setattr__(self, "reason", _require_non_empty(self.reason, "reason"))


@dataclass(frozen=True)
class Insight:
    """Human-readable product insight for brand and PR teams."""

    what_happened: str
    why_it_happened: str
    recommendation: str
    severity: Severity
    supporting_keywords: tuple[KeywordScore, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "what_happened",
            _require_non_empty(self.what_happened, "what_happened"),
        )
        object.__setattr__(
            self,
            "why_it_happened",
            _require_non_empty(self.why_it_happened, "why_it_happened"),
        )
        object.__setattr__(
            self,
            "recommendation",
            _require_non_empty(self.recommendation, "recommendation"),
        )
