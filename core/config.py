"""Configuration primitives shared across modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MonitoringConfig:
    """Runtime thresholds used by rule-based monitoring logic.

    The defaults are intentionally conservative for a first production slice:
    downstream modules can detect meaningful negative shifts without requiring
    large historical datasets.
    """

    brand_name: str
    negative_sentiment_threshold: float = -0.35
    volume_spike_multiplier: float = 1.75
    velocity_threshold: float = 0.25
    minimum_mentions_for_alert: int = 5
    max_keywords: int = 8

    def __post_init__(self) -> None:
        brand_name = self.brand_name.strip()
        if not brand_name:
            raise ValueError("brand_name must not be empty")
        if not -1.0 <= self.negative_sentiment_threshold <= 0.0:
            raise ValueError("negative_sentiment_threshold must be between -1.0 and 0.0")
        if self.volume_spike_multiplier <= 1.0:
            raise ValueError("volume_spike_multiplier must be greater than 1.0")
        if self.velocity_threshold < 0.0:
            raise ValueError("velocity_threshold must be non-negative")
        if self.minimum_mentions_for_alert < 1:
            raise ValueError("minimum_mentions_for_alert must be at least 1")
        if self.max_keywords < 1:
            raise ValueError("max_keywords must be at least 1")

        object.__setattr__(self, "brand_name", brand_name)
