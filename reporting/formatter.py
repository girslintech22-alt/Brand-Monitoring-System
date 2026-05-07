"""Deterministic report formatting for brand intelligence runs."""

from __future__ import annotations

from collections import Counter

from core.schemas import AggregatedMetrics, AnomalySignal, BrandMention, CleanMention, Insight


class ReportBuilder:
    """Build a compact, meaningful report from pipeline outputs."""

    _ACTION_PRIORITY = {"buying": 0, "comparison": 1}
    _CONCERN_PRIORITY = {"fit": 0, "quality": 1, "price": 2, "comfort": 3, "performance": 4}
    _TOPIC_PRIORITY = {
        "buying": 0,
        "comparison": 1,
        "fit": 2,
        "quality": 3,
        "price": 4,
        "comfort": 5,
        "performance": 6,
    }

    def run(
        self,
        *,
        query: str,
        mentions: tuple[BrandMention, ...],
        processed_mentions: tuple[CleanMention, ...] | None = None,
        insights: tuple[Insight, ...],
        status: str,
        errors: tuple[str, ...],
        metrics: AggregatedMetrics | None = None,
        signal: AnomalySignal | None = None,
    ) -> dict[str, object]:
        normalized_metrics = metrics if isinstance(metrics, AggregatedMetrics) else None
        normalized_signal = signal if isinstance(signal, AnomalySignal) else None
        mention_count = (
            normalized_metrics.mention_count if normalized_metrics is not None else len(mentions)
        )
        topics = self._build_intent_topics(processed_mentions or ())
        summary = self._summary_text(
            status=status,
            mention_count=mention_count,
            topics=topics,
            metrics=normalized_metrics,
        )

        return {
            "query": query,
            "status": status,
            "summary": summary,
            "mention_count": mention_count,
            "topics": topics,
            "top_positive_keywords": self._serialize_keywords(normalized_metrics, positive=True),
            "top_negative_keywords": self._serialize_keywords(normalized_metrics, positive=False),
            "insights": [
                {
                    "what_happened": insight.what_happened,
                    "why_it_happened": insight.why_it_happened,
                    "recommendation": insight.recommendation,
                    "severity": insight.severity,
                }
                for insight in insights
            ],
            "errors": list(errors),
        }

    def _summary_text(
        self,
        *,
        status: str,
        mention_count: int,
        topics: list[dict[str, object]],
        metrics: AggregatedMetrics | None,
    ) -> str:
        if status == "empty_query":
            return "Enter a brand or keyword to run brand intelligence."
        if status == "no_mentions" or mention_count == 0:
            return "No recent brand mentions were found for this query."
        if status == "partial":
            return "The analysis completed with limited results because part of the pipeline failed."
        if not topics:
            return f"Collected {mention_count} mention(s) for this query."

        ranked_intents = [str(topic["name"]) for topic in topics]
        action_intents = self._rank_intents(ranked_intents[:3], self._ACTION_PRIORITY)[:2]
        concern_intents = self._rank_intents(ranked_intents, self._CONCERN_PRIORITY)[:2]
        tone = self._sentiment_tone(metrics.average_sentiment if metrics is not None else 0.0)

        action_text = self._join_labels(action_intents, fallback=ranked_intents[:2])
        concern_text = self._join_labels(concern_intents, fallback=ranked_intents[1:4])

        if concern_text:
            return f"Users are actively {action_text}, with the strongest questions around {concern_text}. Sentiment stays mostly {tone}."
        return f"Users are actively {action_text}. Sentiment stays mostly {tone}."

    def _serialize_keywords(
        self,
        metrics: AggregatedMetrics | None,
        *,
        positive: bool,
    ) -> list[dict[str, object]]:
        if metrics is None:
            return []

        filtered = [
            keyword
            for keyword in metrics.keywords
            if (keyword.sentiment_score > 0 if positive else keyword.sentiment_score < 0)
        ]
        return [
            {
                "term": keyword.term,
                "count": keyword.count,
                "sentiment_score": keyword.sentiment_score,
            }
            for keyword in filtered[:3]
        ]

    def _build_intent_topics(
        self,
        processed_mentions: tuple[CleanMention, ...],
    ) -> list[dict[str, object]]:
        if not processed_mentions:
            return []

        grouped: dict[str, list[CleanMention]] = {}
        counts: Counter[str] = Counter()
        for mention in processed_mentions:
            if not isinstance(mention, CleanMention):
                continue
            tags = mention.metadata.get("intent_tags", ())
            if not isinstance(tags, (tuple, list)):
                continue
            for tag in tags:
                intent = str(tag)
                grouped.setdefault(intent, []).append(mention)
                counts[intent] += 1

        if not grouped:
            return []

        ranked_topics = sorted(
            grouped.items(),
            key=lambda item: (-counts[item[0]], self._TOPIC_PRIORITY.get(item[0], 99), item[0]),
        )
        topics: list[dict[str, object]] = []
        for topic_name, topic_mentions in ranked_topics:
            top_examples = sorted(
                topic_mentions,
                key=lambda mention: (
                    -float(mention.metadata.get("importance_score", 0.0)),
                    -mention.created_at.timestamp(),
                    mention.external_id,
                ),
            )[:2]
            topics.append(
                {
                    "name": topic_name,
                    "volume": counts[topic_name],
                    "examples": [mention.clean_text for mention in top_examples],
                }
            )
        return topics

    @staticmethod
    def _sentiment_tone(score: float) -> str:
        if score <= -0.3:
            return "negative"
        if score >= 0.25:
            return "positive"
        return "mixed"

    @staticmethod
    def _join_labels(labels: list[str], fallback: list[str]) -> str:
        values = [ReportBuilder._label_for_summary(label) for label in (labels or fallback)]
        if not values:
            return "discussing the brand"
        if len(values) == 1:
            return values[0]
        if len(values) == 2:
            return f"{values[0]} and {values[1]}"
        return f"{values[0]}, {values[1]}, and {values[2]}"

    @staticmethod
    def _label_for_summary(label: str) -> str:
        mappings = {
            "comparison": "comparing options",
            "buying": "making purchase decisions",
        }
        return mappings.get(label, label)

    @staticmethod
    def _rank_intents(intents: list[str], priority: dict[str, int]) -> list[str]:
        ranked = [intent for intent in intents if intent in priority]
        return sorted(ranked, key=lambda intent: priority[intent])
