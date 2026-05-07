from __future__ import annotations

import json
from datetime import datetime, timezone
from urllib.error import URLError

from core.schemas import BrandMention
from ingestion.reddit_client import RedditClient
from ingestion.youtube_client import MAX_COMMENTS_PER_VIDEO, MAX_VIDEOS, YouTubeClient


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


def test_reddit_client_caps_limit_to_eighty_posts() -> None:
    def transport(url: str, headers: dict[str, str], timeout: float) -> bytes:
        assert "limit=80" in url
        return json.dumps({"data": {"children": []}}).encode("utf-8")

    client = RedditClient(transport=transport)

    assert client.search("acme", limit=500) == []


def test_youtube_client_limits_videos_and_comments() -> None:
    payload = {
        "videos": [
            {
                "id": f"video-{index}",
                "title": f"Acme review {index}",
                "description": "Useful breakdown",
                "published_at": "2026-05-07T10:00:00Z",
                "channel": "Channel",
                "like_count": index,
                "comment_count": 20,
                "comments": [
                    {
                        "id": f"comment-{index}-{comment_index}",
                        "text": f"Acme comment {comment_index}",
                        "published_at": "2026-05-07T10:00:00Z",
                        "author": "Viewer",
                        "like_count": comment_index,
                    }
                    for comment_index in range(12)
                ],
            }
            for index in range(12)
        ]
    }

    def transport(resource: str, headers: dict[str, str], timeout: float) -> bytes:
        if resource.startswith("search:"):
            return json.dumps(payload).encode("utf-8")
        raise AssertionError("unexpected comment fetch when inline comments exist")

    client = YouTubeClient(transport=transport)

    mentions = client.search("acme", video_limit=20, comments_per_video=20)

    assert len(mentions) == MAX_VIDEOS * (1 + MAX_COMMENTS_PER_VIDEO)
    assert mentions[0].source == "youtube"
    assert mentions[0].metadata["content_type"] == "video"


def test_youtube_client_returns_empty_list_for_malformed_payload() -> None:
    client = YouTubeClient(
        transport=lambda resource, headers, timeout: json.dumps({"unexpected": []}).encode("utf-8")
    )

    assert client.search("acme") == []


def test_youtube_client_fetches_comments_per_video_when_not_embedded() -> None:
    search_payload = {
        "videos": [
            {
                "id": "video-1",
                "title": "Acme Pegasus Review",
                "description": "Tester review",
                "published_at": "2026-05-07T10:00:00Z",
                "channel": "Channel",
                "like_count": 12,
                "comment_count": 2,
            }
        ]
    }
    comment_payload = {
        "comments": [
            {
                "id": "comment-1",
                "text": "fit feels tight but quality seems good",
                "published_at": "2026-05-07T11:00:00Z",
                "author": "Viewer",
                "like_count": 5,
            },
            {
                "id": "comment-2",
                "text": "worth buying for daily running",
                "published_at": "2026-05-07T12:00:00Z",
                "author": "Viewer Two",
                "like_count": 3,
            },
        ]
    }

    def transport(resource: str, headers: dict[str, str], timeout: float) -> bytes:
        if resource == "search:acme":
            return json.dumps(search_payload).encode("utf-8")
        if resource == "comments:video-1":
            assert headers["X-Comment-Limit"] == "8"
            return json.dumps(comment_payload).encode("utf-8")
        raise AssertionError(f"unexpected resource {resource}")

    client = YouTubeClient(transport=transport)

    mentions = client.search("acme")

    assert len(mentions) == 3
    assert mentions[1].metadata["content_type"] == "comment"
    assert mentions[1].metadata["video_title"] == "Acme Pegasus Review"
