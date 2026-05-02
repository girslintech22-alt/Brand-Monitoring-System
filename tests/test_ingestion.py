from __future__ import annotations

import json
from datetime import datetime, timezone
from urllib.error import URLError

from core.schemas import BrandMention
from ingestion.reddit_client import RedditClient


def _transport_for(payload: object):
    def transport(url: str, headers: dict[str, str], timeout: float) -> bytes:
        assert "search.json" in url
        assert "q=acme" in url
        assert headers["User-Agent"]
        assert timeout == 10.0
        return json.dumps(payload).encode("utf-8")

    return transport


def test_reddit_client_successful_fetch_returns_brand_mentions() -> None:
    payload = {
        "data": {
            "children": [
                {
                    "kind": "t3",
                    "data": {
                        "id": "abc123",
                        "title": "Acme app outage",
                        "selftext": "Checkout has been failing all morning.",
                        "created_utc": 1777802400,
                        "author": "customer_one",
                        "permalink": "/r/acme/comments/abc123/acme_app_outage/",
                        "subreddit": "acme",
                        "score": 42,
                        "num_comments": 9,
                    },
                }
            ]
        }
    }
    client = RedditClient(transport=_transport_for(payload))

    mentions = client.search("acme")

    assert len(mentions) == 1
    mention = mentions[0]
    assert isinstance(mention, BrandMention)
    assert mention.source == "reddit"
    assert mention.external_id == "abc123"
    assert mention.text == "Acme app outage\nCheckout has been failing all morning."
    assert mention.created_at == datetime(2026, 5, 3, 10, 0, tzinfo=timezone.utc)
    assert mention.author == "customer_one"
    assert mention.url == "https://www.reddit.com/r/acme/comments/abc123/acme_app_outage/"
    assert mention.metadata["subreddit"] == "acme"
    assert mention.metadata["score"] == 42


def test_reddit_client_empty_result_returns_empty_list() -> None:
    client = RedditClient(transport=_transport_for({"data": {"children": []}}))

    assert client.search("acme") == []


def test_reddit_client_empty_keyword_returns_empty_list_without_transport_call() -> None:
    def transport(url: str, headers: dict[str, str], timeout: float) -> bytes:
        raise AssertionError("transport should not be called for empty keywords")

    client = RedditClient(transport=transport)

    assert client.search("   ") == []


def test_reddit_client_api_failure_returns_empty_list() -> None:
    def failing_transport(url: str, headers: dict[str, str], timeout: float) -> bytes:
        raise URLError("temporary failure")

    client = RedditClient(transport=failing_transport)

    assert client.search("acme") == []


def test_reddit_client_malformed_top_level_response_returns_empty_list() -> None:
    client = RedditClient(transport=_transport_for({"unexpected": "shape"}))

    assert client.search("acme") == []


def test_reddit_client_malformed_post_is_skipped() -> None:
    payload = {
        "data": {
            "children": [
                {"kind": "t3", "data": {"id": "missing-created", "title": "Acme"}},
                {
                    "kind": "t3",
                    "data": {
                        "id": "valid",
                        "title": "Acme pricing concern",
                        "created_utc": 1777802400,
                    },
                },
            ]
        }
    }
    client = RedditClient(transport=_transport_for(payload))

    mentions = client.search("acme")

    assert [mention.external_id for mention in mentions] == ["valid"]
