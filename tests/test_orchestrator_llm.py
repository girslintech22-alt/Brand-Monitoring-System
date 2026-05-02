from __future__ import annotations

from datetime import datetime, timezone

from core.schemas import BrandMention, Insight
from llm.client import LLMClient, MockLLMProvider
from orchestrator.runner import BrandIntelligenceRunner


NOW = datetime(2026, 5, 3, 10, 0, tzinfo=timezone.utc)


class StubIngestionClient:
    def search(self, keyword: str, limit: int = 25) -> list[BrandMention]:
        return [
            BrandMention(
                source="reddit",
                external_id="abc123",
                text="Acme checkout outage",
                created_at=NOW,
            )
        ]


class StubInsightsStep:
    def __init__(self, insight: Insight) -> None:
        self.insight = insight

    def run(self, agent_result: object) -> tuple[Insight, ...]:
        return (self.insight,)


def _insight() -> Insight:
    return Insight(
        what_happened="Negative sentiment crossed the alert threshold.",
        why_it_happened="negative_spike: driven by keywords outage.",
        recommendation="Review recent mentions.",
        severity="medium",
    )


def test_runner_enhances_insights_with_llm_by_default() -> None:
    provider = MockLLMProvider(
        name="mock",
        response="Post a checkout status update and route outage reports to support.",
    )
    runner = BrandIntelligenceRunner(
        ingestion_client=StubIngestionClient(),
        insights_step=StubInsightsStep(_insight()),
        llm_client=LLMClient([provider]),
    )

    response = runner.run_brand_query("acme")

    assert response.insights[0].recommendation == (
        "Post a checkout status update and route outage reports to support."
    )
    assert response.report["insights"][0]["recommendation"] == (
        "Post a checkout status update and route outage reports to support."
    )
    assert len(provider.prompts) == 1
    assert "Current recommendation: Review recent mentions." in provider.prompts[0]


def test_runner_skips_llm_when_flag_is_false() -> None:
    provider = MockLLMProvider(name="mock", response="Enhanced recommendation")
    runner = BrandIntelligenceRunner(
        ingestion_client=StubIngestionClient(),
        insights_step=StubInsightsStep(_insight()),
        llm_client=LLMClient([provider]),
    )

    response = runner.run_brand_query("acme", use_llm=False)

    assert response.insights[0].recommendation == "Review recent mentions."
    assert provider.prompts == []


def test_runner_keeps_original_insight_when_llm_providers_fail() -> None:
    provider = MockLLMProvider(name="mock", should_fail=True)
    runner = BrandIntelligenceRunner(
        ingestion_client=StubIngestionClient(),
        insights_step=StubInsightsStep(_insight()),
        llm_client=LLMClient([provider]),
    )

    response = runner.run_brand_query("acme")

    assert response.insights[0].recommendation == "Review recent mentions."
    assert response.insights[0].what_happened == "Negative sentiment crossed the alert threshold."
    assert provider.prompts
