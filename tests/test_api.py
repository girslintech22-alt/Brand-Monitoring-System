from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from api.app import create_app
from core.schemas import BrandMention, Insight
from orchestrator.runner import OrchestratorResponse


NOW = datetime(2026, 5, 7, 10, 0, tzinfo=timezone.utc)


class StubRunner:
    def __init__(self, response: OrchestratorResponse) -> None:
        self.response = response
        self.calls: list[tuple[str, int, bool]] = []

    def run_brand_query(
        self,
        query: str,
        limit: int = 25,
        use_llm: bool = True,
    ) -> OrchestratorResponse:
        self.calls.append((query, limit, use_llm))
        return self.response


def _response(
    *,
    status: str = "ok",
    mention_count: int = 1,
    mentions: tuple[BrandMention, ...] | None = None,
    insights: tuple[Insight, ...] = (),
) -> OrchestratorResponse:
    final_mentions = mentions
    if final_mentions is None:
        final_mentions = (
            BrandMention(
                source="reddit",
                external_id="abc123",
                text="Acme outage discussion",
                created_at=NOW,
                url="https://www.reddit.com/r/acme/comments/abc123/",
                author="customer_one",
                metadata={"subreddit": "acme"},
            ),
        )

    return OrchestratorResponse(
        query="acme",
        status=status,
        mention_count=mention_count,
        mentions=final_mentions,
        insights=insights,
        report={
            "query": "acme",
            "status": status,
            "summary": {
                "mention_count": mention_count,
                "insight_count": len(insights),
                "message": "placeholder",
            },
            "insights": [],
            "errors": [],
        },
        errors=(),
    )


def test_analyze_endpoint_returns_structured_orchestrator_response() -> None:
    insight = Insight(
        what_happened="Negative sentiment crossed the alert threshold.",
        why_it_happened="negative_spike: driven by keywords outage.",
        recommendation="Post a status update.",
        severity="high",
    )
    runner = StubRunner(_response(insights=(insight,)))
    client = TestClient(create_app(runner))

    response = client.post("/analyze", json={"brand": "acme", "limit": 10})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["query"] == "acme"
    assert body["mention_count"] == 1
    assert body["insights"][0]["what_happened"] == insight.what_happened
    assert body["insights"][0]["recommendation"] == "Post a status update."
    assert runner.calls == [("acme", 10, True)]


def test_analyze_endpoint_handles_empty_brand() -> None:
    runner = StubRunner(
        _response(
            status="empty_query",
            mention_count=0,
            mentions=(),
        )
    )
    client = TestClient(create_app(runner))

    response = client.post("/analyze", json={"brand": "   "})

    assert response.status_code == 400
    assert response.json()["status"] == "empty_query"
    assert runner.calls == [("   ", 25, True)]


def test_analyze_endpoint_handles_no_mentions() -> None:
    runner = StubRunner(
        _response(
            status="no_mentions",
            mention_count=0,
            mentions=(),
        )
    )
    client = TestClient(create_app(runner))

    response = client.post("/analyze", json={"brand": "acme"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "no_mentions"
    assert body["mention_count"] == 0
    assert body["mentions"] == []
