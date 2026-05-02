"""Mention text cleaning."""

from __future__ import annotations

import re

from core.schemas import BrandMention, CleanMention

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_mentions(mentions: list[BrandMention]) -> tuple[CleanMention, ...]:
    """Clean raw mention text into deterministic ``CleanMention`` objects."""

    cleaned_mentions: list[CleanMention] = []
    for mention in mentions:
        clean_text = _clean_text(mention.text)
        if not clean_text:
            continue

        cleaned_mentions.append(
            CleanMention(
                source=mention.source,
                external_id=mention.external_id,
                original_text=mention.text,
                clean_text=clean_text,
                created_at=mention.created_at,
                url=mention.url,
                metadata=dict(mention.metadata),
            )
        )

    return tuple(cleaned_mentions)


def _clean_text(text: str) -> str:
    without_urls = _URL_PATTERN.sub(" ", text)
    normalized = _WHITESPACE_PATTERN.sub(" ", without_urls)
    return normalized.strip().lower()
