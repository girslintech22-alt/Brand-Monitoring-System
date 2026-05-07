"""Thin orchestration layer for on-demand brand intelligence runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from agent.engine import run_agent
from analysis.analyzer import analyze_mentions
from core.logging import get_logger
from core.schemas import AggregatedMetrics, AnomalySignal, BrandMention, CleanMention, Insight
from ingestion.interfaces import MentionSourceClient
from insights.generator import generate_insights
from llm.client import LLMClient
from processing.cleaner import clean_mentions
from reporting.formatter import ReportBuilder

logger = get_logger(__name__)

RunStatus = Literal["ok", "empty_query", "no_mentions", "partial"]


@dataclass(frozen=True)
class OrchestratorResponse:
    """Report-ready response returned by a brand intelligence query run."""

    query: str
    status: RunStatus
    mention_count: int
    mentions: tuple[BrandMention, ...]
    report: dict[str, object]
    insights: tuple[Insight, ...] = ()
    errors: tuple[str, ...] = ()


class ProcessingStep(Protocol):
    """Future processing module boundary."""

    def run(self, mentions: tuple[BrandMention, ...]) -> tuple[CleanMention, ...]:
        """Return processed mention data."""


class AnalysisStep(Protocol):
    """Future analysis module boundary."""

    def run(self, processed_mentions: tuple[CleanMention, ...]) -> AggregatedMetrics:
        """Return analyzed metrics."""


class AgentStep(Protocol):
    """Future agent module boundary."""

    def run(self, analysis_result: AggregatedMetrics) -> AnomalySignal:
        """Return agent decision signals."""


class InsightsStep(Protocol):
    """Future insights module boundary."""

    def run(self, agent_result: AnomalySignal) -> tuple[Insight, ...]:
        """Return human-readable insights."""


class ReportingStep(Protocol):
    """Future reporting module boundary."""

    def run(
        self,
        *,
        query: str,
        mentions: tuple[BrandMention, ...],
        processed_mentions: tuple[CleanMention, ...] | None = None,
        insights: tuple[Insight, ...],
        status: RunStatus,
        errors: tuple[str, ...],
        metrics: AggregatedMetrics | None = None,
        signal: AnomalySignal | None = None,
    ) -> dict[str, object]:
        """Return a report-ready dictionary."""


class _ProcessingAdapter:
    def run(self, mentions: tuple[BrandMention, ...]) -> tuple[CleanMention, ...]:
        return clean_mentions(list(mentions))


class _AnalysisAdapter:
    def run(self, processed_mentions: tuple[CleanMention, ...]) -> AggregatedMetrics:
        return analyze_mentions(processed_mentions)


class _AgentAdapter:
    def run(self, analysis_result: AggregatedMetrics) -> AnomalySignal:
        return run_agent(analysis_result)


class _InsightsAdapter:
    def run(self, agent_result: AnomalySignal) -> tuple[Insight, ...]:
        return generate_insights(agent_result)


@dataclass
class BrandIntelligenceRunner:
    """Coordinate brand intelligence modules without owning their logic."""

    ingestion_client: MentionSourceClient
    processing_step: ProcessingStep = field(default_factory=_ProcessingAdapter)
    analysis_step: AnalysisStep = field(default_factory=_AnalysisAdapter)
    agent_step: AgentStep = field(default_factory=_AgentAdapter)
    insights_step: InsightsStep = field(default_factory=_InsightsAdapter)
    reporting_step: ReportingStep = field(default_factory=ReportBuilder)
    llm_client: LLMClient | None = None

    def run_brand_query(
        self,
        query: str,
        limit: int = 25,
        use_llm: bool = True,
    ) -> OrchestratorResponse:
        """Run the on-demand brand intelligence pipeline for a query."""

        normalized_query = query.strip()
        if not normalized_query:
            return self._build_response(
                query=normalized_query,
                mentions=(),
                insights=(),
                status="empty_query",
                errors=(),
            )

        errors: list[str] = []
        raw_mentions = tuple(self.ingestion_client.search(normalized_query, limit=limit))
        status: RunStatus = "ok" if raw_mentions else "no_mentions"
        metrics: AggregatedMetrics | None = None
        agent_result: AnomalySignal | None = None
        processed: tuple[CleanMention, ...] | None = None

        if not raw_mentions:
            return self._build_response(
                query=normalized_query,
                mentions=(),
                insights=(),
                status=status,
                errors=tuple(errors),
                metrics=None,
                signal=None,
                mention_count=0,
                processed_mentions=(),
            )

        try:
            processed = self.processing_step.run(raw_mentions)
            metrics = self.analysis_step.run(processed)
            agent_result = self.agent_step.run(metrics)
            insights = self.insights_step.run(agent_result)
            if raw_mentions and not insights:
                insights = generate_insights(agent_result)
            if use_llm:
                insights = self._enhance_insights(tuple(insights))
        except Exception as exc:
            logger.error("Pipeline step failed for query '%s': %s", normalized_query, exc)
            errors.append(str(exc))
            status = "partial"
            insights = ()

        return self._build_response(
            query=normalized_query,
            mentions=self._trim_mentions(raw_mentions),
            insights=tuple(insights),
            status=status,
            errors=tuple(errors),
            metrics=metrics,
            signal=agent_result,
            mention_count=len(raw_mentions),
            processed_mentions=processed,
        )

    def _enhance_insights(self, insights: tuple[Insight, ...]) -> tuple[Insight, ...]:
        if self.llm_client is None:
            return insights

        return tuple(self._enhance_insight(insight) for insight in insights)

    def _enhance_insight(self, insight: Insight) -> Insight:
        prompt = (
            "Rewrite this brand intelligence recommendation so it is concise, "
            "specific, and actionable for a non-technical brand manager.\n"
            f"What happened: {insight.what_happened}\n"
            f"Why it happened: {insight.why_it_happened}\n"
            f"Current recommendation: {insight.recommendation}"
        )
        enhanced_recommendation = self.llm_client.generate_with_fallback(
            prompt=prompt,
            fallback_text=insight.recommendation,
        )
        return Insight(
            what_happened=insight.what_happened,
            why_it_happened=insight.why_it_happened,
            recommendation=enhanced_recommendation,
            severity=insight.severity,
            supporting_keywords=insight.supporting_keywords,
        )

    def _build_response(
        self,
        *,
        query: str,
        mentions: tuple[BrandMention, ...],
        insights: tuple[Insight, ...],
        status: RunStatus,
        errors: tuple[str, ...],
        metrics: AggregatedMetrics | None = None,
        signal: AnomalySignal | None = None,
        mention_count: int | None = None,
        processed_mentions: tuple[CleanMention, ...] | None = None,
    ) -> OrchestratorResponse:
        report = self.reporting_step.run(
            query=query,
            mentions=mentions,
            processed_mentions=processed_mentions,
            insights=insights,
            status=status,
            errors=errors,
            metrics=metrics,
            signal=signal,
        )
        final_mention_count = mention_count if mention_count is not None else len(mentions)
        return OrchestratorResponse(
            query=query,
            status=status,
            mention_count=final_mention_count,
            mentions=mentions,
            insights=insights,
            report=report,
            errors=errors,
        )

    @staticmethod
    def _trim_mentions(mentions: tuple[BrandMention, ...]) -> tuple[BrandMention, ...]:
        return tuple(sorted(mentions, key=lambda mention: mention.created_at, reverse=True)[:10])
