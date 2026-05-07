from __future__ import annotations

from datetime import datetime, timezone

from core.schemas import BrandMention, Insight
from orchestrator.runner import BrandIntelligenceRunner


NOW = datetime(2026, 5, 3, 10, 0, tzinfo=timezone.utc)


class StubIngestionClient:
    def __init__(self, mentions: list[BrandMention]) -> None:
        self.mentions = mentions
        self.calls: list[tuple[str, int]] = []

    def search(self, keyword: str, limit: int = 25) -> list[BrandMention]:
        self.calls.append((keyword, limit))
        return self.mentions


class RecordingStep:
    def __init__(self, output: object) -> None:
        self.output = output
        self.inputs: list[object] = []

    def run(self, value: object) -> object:
        self.inputs.append(value)
        return self.output


class StubInsightsStep:
    def __init__(self, insights: tuple[Insight, ...]) -> None:
        self.insights = insights
        self.inputs: list[object] = []

    def run(self, value: object) -> tuple[Insight, ...]:
        self.inputs.append(value)
        return self.insights


class FailingStep:
    def run(self, value: object) -> object:
        raise RuntimeError("analysis unavailable")


def _mention() -> BrandMention:
    return BrandMention(
        source="reddit",
        external_id="abc123",
        text="Acme checkout outage",
        created_at=NOW,
        url="https://www.reddit.com/r/acme/comments/abc123/",
        author="customer_one",
        metadata={"subreddit": "acme"},
    )


def _mention_with_id(index: int, text: str) -> BrandMention:
    return BrandMention(
        source="reddit",
        external_id=f"id-{index}",
        text=text,
        created_at=NOW.replace(minute=index % 60),
        metadata={"subreddit": "acme"},
    )


def test_runner_calls_pipeline_in_order_and_returns_report_ready_response() -> None:
    mention = _mention()
    ingestion = StubIngestionClient([mention])
    processed = ("processed",)
    analysis = {"analysis": "placeholder"}
    agent_result = {"agent": "placeholder"}
    insight = Insight(
        what_happened="Mentions were collected for Acme.",
        why_it_happened="A Reddit post matched the query.",
        recommendation="Review the collected mentions when analysis is enabled.",
        severity="low",
    )
    processing_step = RecordingStep(processed)
    analysis_step = RecordingStep(analysis)
    agent_step = RecordingStep(agent_result)
    insights_step = StubInsightsStep((insight,))
    runner = BrandIntelligenceRunner(
        ingestion_client=ingestion,
        processing_step=processing_step,
        analysis_step=analysis_step,
        agent_step=agent_step,
        insights_step=insights_step,
    )

    response = runner.run_brand_query("  acme  ", limit=10)

    assert ingestion.calls == [("acme", 10)]
    assert processing_step.inputs == [(mention,)]
    assert analysis_step.inputs == [processed]
    assert agent_step.inputs == [analysis]
    assert insights_step.inputs == [agent_result]
    assert response.status == "ok"
    assert response.query == "acme"
    assert response.mention_count == 1
    assert response.mentions == (mention,)
    assert response.insights == (insight,)
    assert response.report["mention_count"] == 1
    assert response.report["insights"][0]["recommendation"] == insight.recommendation


def test_runner_empty_query_does_not_call_ingestion() -> None:
    ingestion = StubIngestionClient([_mention()])
    runner = BrandIntelligenceRunner(ingestion_client=ingestion)

    response = runner.run_brand_query("   ")

    assert ingestion.calls == []
    assert response.status == "empty_query"
    assert response.mention_count == 0
    assert response.mentions == ()
    assert response.report["summary"] == "Enter a brand or keyword to run brand intelligence."


def test_runner_no_mentions_returns_no_mentions_status() -> None:
    ingestion = StubIngestionClient([])
    runner = BrandIntelligenceRunner(ingestion_client=ingestion)

    response = runner.run_brand_query("acme")

    assert response.status == "no_mentions"
    assert response.mention_count == 0
    assert response.insights == ()
    assert response.report["summary"] == "No recent brand mentions were found for this query."


def test_runner_returns_partial_response_when_future_step_fails() -> None:
    mention = _mention()
    ingestion = StubIngestionClient([mention])
    runner = BrandIntelligenceRunner(
        ingestion_client=ingestion,
        analysis_step=FailingStep(),
    )

    response = runner.run_brand_query("acme")

    assert response.status == "partial"
    assert response.mention_count == 1
    assert response.mentions == (mention,)
    assert response.insights == ()
    assert response.errors == ("analysis unavailable",)
    assert response.report["errors"] == ["analysis unavailable"]
    assert response.report["summary"] == (
        "The analysis completed with limited results because part of the pipeline failed."
    )


def test_runner_limits_mentions_and_generates_meaningful_defaults() -> None:
    mentions = [
        _mention_with_id(index, f"Acme outage checkout slow {index}")
        for index in range(12)
    ]
    ingestion = StubIngestionClient(mentions)
    runner = BrandIntelligenceRunner(ingestion_client=ingestion)

    response = runner.run_brand_query("acme", use_llm=False)

    assert response.status == "ok"
    assert response.mention_count == 12
    assert len(response.mentions) == 10
    assert len(response.insights) >= 1
    assert isinstance(response.report["summary"], str)
    assert response.report["top_negative_keywords"]
