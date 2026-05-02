"""Interfaces for ingestion adapters."""

from __future__ import annotations

from typing import Protocol

from core.schemas import BrandMention


class MentionSourceClient(Protocol):
    """Contract implemented by brand mention source adapters."""

    def search(self, keyword: str, limit: int = 25) -> list[BrandMention]:
        """Fetch mentions for a keyword and return normalized schema objects."""
