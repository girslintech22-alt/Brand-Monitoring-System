from __future__ import annotations

from datetime import datetime, timezone

from core.schemas import BrandMention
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
    mention = _mention("  Acme   Running   Shoe\nFeels\tVery\tComfortable  ")

    result = clean_mentions([mention])

    assert len(result) == 1
    assert result[0].source == "reddit"
    assert result[0].external_id == "abc123"
    assert result[0].original_text == "Acme   Running   Shoe\nFeels\tVery\tComfortable"
    assert result[0].clean_text == "acme running shoe feels very comfortable"
    assert result[0].created_at == NOW
    assert result[0].url == "https://www.reddit.com/r/acme/comments/abc123/"
    assert result[0].metadata["subreddit"] == "acme"
    assert result[0].metadata["importance_score"] > 0.0
    assert result[0].metadata["intent_tags"] == ("comfort", "performance")


def test_clean_mentions_removes_urls() -> None:
    mention = _mention("Is this Acme shoe worth buying https://example.com/acme or www.acme.test right now")

    result = clean_mentions([mention])

    assert len(result) == 1
    assert result[0].clean_text == "is this acme shoe worth buying or right now"


def test_clean_mentions_skips_empty_text_after_cleaning() -> None:
    mentions = [
        _mention("https://example.com"),
        _mention("   www.example.com/path   "),
        _mention("tiny post"),
        _mention("Acme payment outage is affecting checkout"),
    ]

    result = clean_mentions(mentions)

    assert len(result) == 1
    assert result[0].clean_text == "acme payment outage is affecting checkout"


def test_clean_mentions_does_not_mutate_input_objects() -> None:
    metadata = {"subreddit": "acme"}
    mention = _mention("Acme fit and sizing questions keep coming up today", metadata=metadata)
    original_text = mention.text
    original_metadata = dict(mention.metadata)

    result = clean_mentions([mention])
    result[0].metadata["subreddit"] = "changed"

    assert mention.text == original_text
    assert mention.metadata == original_metadata
    assert metadata == original_metadata


def test_clean_mentions_reduces_large_dataset_to_top_mentions() -> None:
    mentions = [
        BrandMention(
            source="reddit",
            external_id=f"id-{index}",
            text=f"Acme checkout outage discussion with customer detail {index}",
            created_at=NOW,
            metadata={"score": index, "num_comments": index // 2},
        )
        for index in range(35)
    ]

    result = clean_mentions(mentions)

    assert len(result) == 8
    assert result[0].external_id == "id-34"
    assert result[-1].external_id == "id-27"


def test_clean_mentions_scoring_prioritizes_meaningful_content() -> None:
    mentions = [
        _mention(
            "Is Acme quality reliable for daily running and long-term durability",
            metadata={"score": 2, "num_comments": 1},
        ),
        _mention(
            "Is Acme quality reliable for daily running and long-term durability",
            metadata={"score": 50, "num_comments": 20},
        ),
    ]

    result = clean_mentions(mentions)

    assert len(result) == 2
    assert result[0].metadata["importance_score"] > result[1].metadata["importance_score"]


def test_clean_mentions_assigns_topic_from_rules() -> None:
    mentions = [
        _mention("Acme checkout purchase advice and sizing help for first time buyers"),
        _mention("Acme pricing feels expensive compared with competitors and cheaper alternatives"),
        _mention("Acme running shoe feels comfortable during training and long mileage"),
    ]

    result = clean_mentions(mentions)

    actual_tags = {mention.clean_text: mention.metadata["intent_tags"] for mention in result}
    assert actual_tags == {
        "acme checkout purchase advice and sizing help for first time buyers": ("buying", "fit"),
        "acme pricing feels expensive compared with competitors and cheaper alternatives": ("comparison", "price"),
        "acme running shoe feels comfortable during training and long mileage": ("comfort", "performance"),
    }


def test_clean_mentions_filters_noise_and_keeps_representative_mentions() -> None:
    mentions = [
        _mention("nice"),
        _mention("cool shoe"),
        _mention("subscribe for more sneaker content and giveaway"),
        _mention("Should I buy Acme for marathon training if the fit runs tight"),
        _mention("Comparing Acme with Brooks because the price feels high"),
        _mention("Acme comfort is great for long runs but sizing is narrow"),
    ]

    result = clean_mentions(mentions)

    assert len(result) == 3
    assert all("subscribe" not in mention.clean_text for mention in result)
    assert all("nice" != mention.clean_text for mention in result)


def test_clean_mentions_preserves_both_sources_when_available() -> None:
    mentions = [
        BrandMention(
            source="reddit",
            external_id="reddit-1",
            text="Should I buy Acme if I need better fit for daily running",
            created_at=NOW,
            metadata={"score": 15, "num_comments": 4},
        ),
        BrandMention(
            source="youtube",
            external_id="youtube-1",
            text="Comparing Acme with Nike because the comfort and price both matter",
            created_at=NOW,
            metadata={"like_count": 20, "comment_count": 6},
        ),
        BrandMention(
            source="reddit",
            external_id="reddit-2",
            text="Acme quality feels reliable for training and long mileage",
            created_at=NOW,
            metadata={"score": 8, "num_comments": 2},
        ),
    ]

    result = clean_mentions(mentions)

    assert {mention.source for mention in result} == {"reddit", "youtube"}


def test_clean_mentions_relaxes_filtering_for_youtube_comments() -> None:
    mentions = [
        BrandMention(
            source="youtube",
            external_id="youtube-comment-1",
            text="too tight sadly",
            created_at=NOW,
            metadata={
                "content_type": "comment",
                "video_title": "Acme Pegasus sizing review",
                "like_count": 7,
            },
        ),
        BrandMention(
            source="youtube",
            external_id="youtube-comment-2",
            text="nice",
            created_at=NOW,
            metadata={
                "content_type": "comment",
                "video_title": "Acme Pegasus sizing review",
                "like_count": 2,
            },
        ),
    ]

    result = clean_mentions(mentions)

    assert [mention.external_id for mention in result] == ["youtube-comment-1"]
    assert result[0].metadata["intent_tags"] == ("fit",)
