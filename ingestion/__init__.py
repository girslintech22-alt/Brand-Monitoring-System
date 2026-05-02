"""Data ingestion adapters for external brand mention sources."""

from ingestion.interfaces import MentionSourceClient
from ingestion.reddit_client import RedditClient

__all__ = ["MentionSourceClient", "RedditClient"]
