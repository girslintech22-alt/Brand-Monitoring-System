"""Thin orchestration layer for on-demand brand intelligence runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from core.logging import get_logger
from core.schemas import BrandMention, Insight
from ingestion.interfaces import MentionSourceClient
from llm.client import LLMClient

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

    def run(self, mentions: tuple[BrandMention, ...]) -> object:
        """Return processed mention data."""


class AnalysisStep(Protocol):
    """Future analysis module boundary."""

    def run(self, processed_mentions: object) -> object:
        """Return analyzed metrics."""


class AgentStep(Protocol):
    """Future agent module boundary."""

    def run(self, analysis_result: object) -> object:
        """Return agent decision signals."""


class InsightsStep(Protocol):
    """Future insights module boundary."""

    def run(self, agent_result: object) -> tuple[Insight, ...]:
        """Return human-readable insights."""


class ReportingStep(Protocol):
    """Future reporting module boundary."""

    def run(
        self,
        *,
        query: str,
        mentions: tuple[BrandMention, ...],
        insights: tuple[Insight, ...],
        status: RunStatus,
        errors: tuple[str, ...],
    ) -> dict[str, object]:
        """Return a report-ready dictionary."""


class _PassThroughProcessing:
    def run(self, mentions: tuple[BrandMention, ...]) -> tuple[BrandMention, ...]:
        return mentions


class _PlaceholderAnalysis:
    def run(self, processed_mentions: object) -> dict[str, object]:
        mentions = processed_mentions if isinstance(processed_mentions, tuple) else ()
        return {
            "mention_count": len(mentions),
            "analysis_status": "not_implemented",
        }


class _PlaceholderAgent:
    def run(self, analysis_result: object) -> dict[str, object]:
        return {
            "agent_status": "not_implemented",
            "analysis": analysis_result,
            "actions_triggered": [],
        }


class _PlaceholderInsights:
    def run(self, agent_result: object) -> tuple[Insight, ...]:
        return ()


class _PlaceholderReporting:
    def run(
        self,
        *,
        query: str,
        mentions: tuple[BrandMention, ...],
        insights: tuple[Insight, ...],
        status: RunStatus,
        errors: tuple[str, ...],
    ) -> dict[str, object]:
        return {
            "query": query,
            "status": status,
            "summary": {
                "mention_count": len(mentions),
                "insight_count": len(insights),
                "message": self._message_for(status, len(mentions)),
            },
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

    @staticmethod
    def _message_for(status: RunStatus, mention_count: int) -> str:
        if status == "empty_query":
            return "Enter a brand or keyword to run brand intelligence."
        if status == "no_mentions":
            return "No mentions were found for this query."
        if status == "partial":
            return "The run completed with recoverable pipeline issues."
        return f"Found {mention_count} mention(s). Downstream intelligence modules are pending."


@dataclass
class BrandIntelligenceRunner:
    """Coordinate brand intelligence modules without owning their logic."""

    ingestion_client: MentionSourceClient
    processing_step: ProcessingStep = field(default_factory=_PassThroughProcessing)
    analysis_step: AnalysisStep = field(default_factory=_PlaceholderAnalysis)
    agent_step: AgentStep = field(default_factory=_PlaceholderAgent)
    insights_step: InsightsStep = field(default_factory=_PlaceholderInsights)
    reporting_step: ReportingStep = field(default_factory=_PlaceholderReporting)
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
        mentions = tuple(self.ingestion_client.search(normalized_query, limit=limit))
        status: RunStatus = "ok" if mentions else "no_mentions"

        try:
            processed = self.processing_step.run(mentions)
            analysis = self.analysis_step.run(processed)
            agent_result = self.agent_step.run(analysis)
            insights = self.insights_step.run(agent_result)
            if use_llm:
                insights = self._enhance_insights(tuple(insights))
        except Exception as exc:
            logger.error("Pipeline step failed for query '%s': %s", normalized_query, exc)
            errors.append(str(exc))
            status = "partial"
            insights = ()

        return self._build_response(
            query=normalized_query,
            mentions=mentions,
            insights=tuple(insights),
            status=status,
            errors=tuple(errors),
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
    ) -> OrchestratorResponse:
        report = self.reporting_step.run(
            query=query,
            mentions=mentions,
            insights=insights,
            status=status,
            errors=errors,
        )
        return OrchestratorResponse(
            query=query,
            status=status,
            mention_count=len(mentions),
            mentions=mentions,
            insights=insights,
            report=report,
            errors=errors,
        )
