from __future__ import annotations

from datetime import datetime, timezone

from core.schemas import BrandMention, CleanMention
from processing.cleaner import clean_mentions


NOW = datetime(2026, 5, 3, 10, 0, tzinfo=timezone.utc)


def _mention(text: str, metadata: dict[str, object] | None = None) -> BrandMention:
    return BrandMention(
        source="reddit",
        external_id="abc123",
        text=text,
        created_at=NOW,
        url="https://www.reddit.com/r/acme/comments/abc123/",
        author="customer_one",
        metadata=metadata or {"subreddit": "acme"},
    )


def test_clean_mentions_normalizes_text() -> None:
    mention = _mention("  Acme   Support\nIs\tSlow  ")

    result = clean_mentions([mention])

    assert result == (
        CleanMention(
            source="reddit",
            external_id="abc123",
            original_text="  Acme   Support\nIs\tSlow  ",
            clean_text="acme support is slow",
            created_at=NOW,
            url="https://www.reddit.com/r/acme/comments/abc123/",
            metadata={"subreddit": "acme"},
        ),
    )


def test_clean_mentions_removes_urls() -> None:
    mention = _mention("Read this https://example.com/acme and www.acme.test now")

    result = clean_mentions([mention])

    assert len(result) == 1
    assert result[0].clean_text == "read this and now"


def test_clean_mentions_skips_empty_text_after_cleaning() -> None:
    mentions = [
        _mention("https://example.com"),
        _mention("   www.example.com/path   "),
        _mention("Acme works"),
    ]

    result = clean_mentions(mentions)

    assert len(result) == 1
    assert result[0].clean_text == "acme works"


def test_clean_mentions_does_not_mutate_input_objects() -> None:
    metadata = {"subreddit": "acme"}
    mention = _mention("Acme https://example.com Support", metadata=metadata)
    original_text = mention.text
    original_metadata = dict(mention.metadata)

    result = clean_mentions([mention])
    result[0].metadata["subreddit"] = "changed"

    assert mention.text == original_text
    assert mention.metadata == original_metadata
    assert metadata == original_metadata
