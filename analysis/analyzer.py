"""Deterministic mention analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import re

from core.schemas import AggregatedMetrics, CleanMention, KeywordScore

_TOKEN_PATTERN = re.compile(r"\b[a-z][a-z0-9]{2,}\b")

_POSITIVE_WORDS = {
    "amazing",
    "excellent",
    "fast",
    "good",
    "great",
    "happy",
    "helpful",
    "improved",
    "love",
    "reliable",
    "resolved",
    "smooth",
}

_NEGATIVE_WORDS = {
    "angry",
    "bad",
    "broken",
    "bug",
    "complaint",
    "crash",
    "delay",
    "down",
    "error",
    "fail",
    "failing",
    "hate",
    "issue",
    "outage",
    "poor",
    "slow",
    "terrible",
    "worse",
}

_STOP_WORDS = {
    "and",
    "are",
    "but",
    "for",
    "from",
    "has",
    "have",
    "not",
    "now",
    "our",
    "the",
    "this",
    "that",
    "was",
    "with",
    "you",
    "your",
}


def analyze_mentions(mentions: tuple[CleanMention, ...]) -> AggregatedMetrics:
    """Analyze cleaned mentions into aggregate sentiment and keywords."""

    if not mentions:
        now = datetime.now(timezone.utc)
        return AggregatedMetrics(
            window_start=now,
            window_end=now + timedelta(microseconds=1),
            mention_count=0,
            average_sentiment=0.0,
            keywords=(),
        )

    sentiment_by_term: dict[str, list[float]] = defaultdict(list)
    keyword_counts: Counter[str] = Counter()
    sentiment_scores: list[float] = []

    for mention in mentions:
        sentiment = _score_sentiment(mention.clean_text)
        sentiment_scores.append(sentiment)
        terms = _extract_terms(mention.clean_text)
        keyword_counts.update(terms)
        for term in set(terms):
            sentiment_by_term[term].append(sentiment)

    keywords = tuple(
        KeywordScore(
            term=term,
            count=count,
            sentiment_score=round(
                sum(sentiment_by_term[term]) / len(sentiment_by_term[term]),
                4,
            ),
        )
        for term, count in sorted(keyword_counts.items(), key=lambda item: (-item[1], item[0]))[:8]
    )

    return AggregatedMetrics(
        window_start=min(mention.created_at for mention in mentions),
        window_end=max(mention.created_at for mention in mentions) + timedelta(microseconds=1),
        mention_count=len(mentions),
        average_sentiment=round(sum(sentiment_scores) / len(sentiment_scores), 4),
        keywords=keywords,
    )


def _score_sentiment(text: str) -> float:
    tokens = _extract_terms(text, include_sentiment_words=True)
    if not tokens:
        return 0.0

    positive_count = sum(1 for token in tokens if token in _POSITIVE_WORDS)
    negative_count = sum(1 for token in tokens if token in _NEGATIVE_WORDS)
    total_signal = positive_count + negative_count
    if total_signal == 0:
        return 0.0

    return max(-1.0, min(1.0, (positive_count - negative_count) / total_signal))


def _extract_terms(text: str, *, include_sentiment_words: bool = False) -> list[str]:
    tokens = _TOKEN_PATTERN.findall(text)
    if include_sentiment_words:
        return tokens
    return [
        token
        for token in tokens
        if token not in _STOP_WORDS
        and token not in _POSITIVE_WORDS
        and token not in _NEGATIVE_WORDS
    ]
