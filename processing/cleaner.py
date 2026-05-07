"""Mention text cleaning."""

from __future__ import annotations

import math
import re

from core.logging import get_logger
from core.schemas import BrandMention, CleanMention

logger = get_logger(__name__)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_PATTERN = re.compile(r"\s+")
_MIN_SELECTED_MENTIONS = 6
_MAX_SELECTED_MENTIONS = 8
_MIN_TEXT_LENGTH = 12
_MIN_TOKEN_COUNT = 3
_PRODUCT_TERMS = (
    "shoe",
    "shoes",
    "model",
    "size",
    "sizing",
    "fit",
    "price",
    "quality",
    "comfort",
    "running",
    "training",
    "cushion",
    "durability",
)
_GENERIC_PRAISE_PATTERNS = (
    "nice",
    "cool",
    "love it",
    "looks good",
    "fire",
    "awesome",
)
_IRRELEVANT_PATTERNS = (
    "haul",
    "subscribe",
    "link in bio",
    "discount code",
    "giveaway",
    "follow me",
)
_HARD_REJECT_PATTERNS = (
    "giveaway",
    "haul",
    "deal",
    "discount",
    "link",
    "http",
    "shirt",
    "hoodie",
    "nba",
)
_BUYING_TERMS = ("buy", "worth", "recommend", "purchase")
_COMPARISON_TERMS = ("vs", "better than", "compare", "comparing", "alternative")
_CONCERN_TERMS = ("fit", "size", "sizing", "quality", "comfort", "price", "tight", "loose")
INTENT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("buying", ("buy", "purchase", "worth", "recommend", "should i buy", "which one should i get", "checkout", "order")),
    ("comparison", ("vs", "versus", "compare", "comparing", "comparison", "alternative", "better option", "better than")),
    ("fit", ("fit", "size", "sizing", "width", "tight", "loose", "true to size")),
    ("comfort", ("comfort", "comfortable", "wearability", "cushion", "soft", "all day")),
    ("quality", ("quality", "durable", "durability", "build", "reliable", "reliability", "broken", "defect", "outage", "issue")),
    ("price", ("price", "pricing", "cost", "value", "expensive", "cheap", "discount", "deal")),
    ("performance", ("running", "training", "workout", "performance", "trail", "gym", "mileage", "usage")),
)


def clean_mentions(mentions: list[BrandMention]) -> tuple[CleanMention, ...]:
    """Clean raw mention text into deterministic ``CleanMention`` objects."""

    strict_candidates: list[CleanMention] = []
    relaxed_candidates: list[CleanMention] = []
    youtube_comments_before = sum(
        1
        for mention in mentions
        if mention.source == "youtube" and mention.metadata.get("content_type") == "comment"
    )
    for mention in mentions:
        clean_text = _clean_text(mention.text)
        if not clean_text:
            continue

        if not _is_meaningful(clean_text, mention):
            continue

        contextual_text = _contextual_text(clean_text, mention)
        intent_tags = _assign_intent_tags(contextual_text)
        if not intent_tags:
            continue

        metadata = dict(mention.metadata)
        metadata["importance_score"] = _importance_score(clean_text, metadata)
        metadata["intent_tags"] = intent_tags
        cleaned_mention = CleanMention(
            source=mention.source,
            external_id=mention.external_id,
            original_text=mention.text,
            clean_text=clean_text,
            created_at=mention.created_at,
            url=mention.url,
            metadata=metadata,
        )
        relaxed_candidates.append(cleaned_mention)
        if _is_representative(contextual_text, intent_tags):
            strict_candidates.append(cleaned_mention)

    selected_mentions = _select_representative_mentions(strict_candidates, relaxed_candidates)
    youtube_comments_after = sum(
        1
        for mention in selected_mentions
        if mention.source == "youtube" and mention.metadata.get("content_type") == "comment"
    )
    logger.info(
        "YouTube comments before filtering: %s, after filtering: %s",
        youtube_comments_before,
        youtube_comments_after,
    )
    return tuple(selected_mentions[:_MAX_SELECTED_MENTIONS])


def _clean_text(text: str) -> str:
    without_urls = _URL_PATTERN.sub(" ", text)
    normalized = _WHITESPACE_PATTERN.sub(" ", without_urls)
    return normalized.strip().lower()


def _is_meaningful(clean_text: str, mention: BrandMention) -> bool:
    tokens = clean_text.split()
    minimum_length = _MIN_TEXT_LENGTH
    minimum_tokens = _MIN_TOKEN_COUNT
    if mention.source == "youtube" and mention.metadata.get("content_type") == "comment":
        minimum_length = 8
        minimum_tokens = 3
    if len(clean_text) < minimum_length or len(tokens) < minimum_tokens:
        return False
    if any(pattern in clean_text for pattern in _HARD_REJECT_PATTERNS):
        return False
    if any(pattern in clean_text for pattern in _IRRELEVANT_PATTERNS):
        return False
    if any(pattern in clean_text for pattern in _GENERIC_PRAISE_PATTERNS) and len(tokens) <= 6:
        return False
    return True


def _importance_score(clean_text: str, metadata: dict[str, object]) -> float:
    upvotes = _number_from_metadata(metadata, "score", "upvotes", "like_count")
    comments = _number_from_metadata(metadata, "num_comments", "comment_count", "reply_count")
    text_length_score = min(len(clean_text), 280) / 280
    score = (math.log1p(upvotes) * 0.45) + (math.log1p(comments) * 0.35) + (text_length_score * 0.2)
    return round(score, 4)


def _number_from_metadata(metadata: dict[str, object], *keys: str) -> float:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return max(0.0, float(value))
    return 0.0


def _assign_intent_tags(clean_text: str) -> tuple[str, ...]:
    tags = [
        intent
        for intent, keywords in INTENT_RULES
        if any(keyword in clean_text for keyword in keywords)
    ]
    return tuple(tags)


def _contextual_text(clean_text: str, mention: BrandMention) -> str:
    if mention.source == "youtube" and mention.metadata.get("content_type") == "comment":
        video_title = mention.metadata.get("video_title")
        if isinstance(video_title, str) and video_title.strip():
            return f"{clean_text} {_clean_text(video_title)}"
    return clean_text


def _is_representative(clean_text: str, intent_tags: tuple[str, ...]) -> bool:
    has_buying_signal = any(term in clean_text for term in _BUYING_TERMS)
    has_comparison_signal = any(term in clean_text for term in _COMPARISON_TERMS)
    has_concern_signal = any(term in clean_text for term in _CONCERN_TERMS)
    has_product_detail = any(term in clean_text for term in _PRODUCT_TERMS)
    is_generic = any(pattern in clean_text for pattern in _GENERIC_PRAISE_PATTERNS)
    return (
        (has_buying_signal or has_comparison_signal or has_concern_signal)
        and has_product_detail
        and not is_generic
    )


def _select_representative_mentions(
    strict_candidates: list[CleanMention],
    relaxed_candidates: list[CleanMention],
) -> list[CleanMention]:
    strict_ranked = _rank_mentions(strict_candidates)
    relaxed_ranked = _rank_mentions(relaxed_candidates)
    selected = _pick_diverse_mentions(strict_ranked, target_count=_MAX_SELECTED_MENTIONS)

    available_sources = {mention.source for mention in relaxed_ranked}
    if len(available_sources) > 1:
        missing_sources = available_sources - {mention.source for mention in selected}
        if missing_sources:
            selected = _inject_missing_sources(selected, relaxed_ranked, missing_sources)

    if len(selected) < _MIN_SELECTED_MENTIONS:
        selected = _fill_to_minimum(selected, relaxed_ranked, _MIN_SELECTED_MENTIONS)

    return selected


def _rank_mentions(mentions: list[CleanMention]) -> list[CleanMention]:
    return sorted(
        mentions,
        key=lambda mention: (
            -_representative_score(mention),
            -float(mention.metadata.get("importance_score", 0.0)),
            -mention.created_at.timestamp(),
            mention.external_id,
        ),
    )


def _representative_score(mention: CleanMention) -> float:
    intent_tags = mention.metadata.get("intent_tags", ())
    if not isinstance(intent_tags, tuple):
        intent_tags = tuple(intent_tags) if isinstance(intent_tags, list) else ()
    intent_weight = len(intent_tags) * 1.3
    action_bonus = 1.0 if any(tag in {"buying", "comparison"} for tag in intent_tags) else 0.0
    concern_bonus = 0.8 if any(tag in {"fit", "comfort", "quality", "price"} for tag in intent_tags) else 0.0
    detail_bonus = 0.5 if any(term in mention.clean_text for term in _PRODUCT_TERMS) else 0.0
    question_bonus = 1.2 if _is_question_like(mention.original_text, mention.clean_text) else 0.0
    comparison_bonus = 1.1 if any(term in mention.clean_text for term in _COMPARISON_TERMS) else 0.0
    uncertainty_bonus = 0.9 if _has_problem_or_uncertainty(mention.clean_text) else 0.0
    base_score = float(mention.metadata.get("importance_score", 0.0))
    return round(
        base_score
        + intent_weight
        + action_bonus
        + concern_bonus
        + detail_bonus
        + question_bonus
        + comparison_bonus
        + uncertainty_bonus,
        4,
    )


def _pick_diverse_mentions(mentions: list[CleanMention], target_count: int) -> list[CleanMention]:
    selected: list[CleanMention] = []
    covered_intents: set[str] = set()
    remaining = mentions[:]

    while remaining and len(selected) < target_count:
        next_index = 0
        for index, mention in enumerate(remaining):
            tags = mention.metadata.get("intent_tags", ())
            tags = tuple(tags) if isinstance(tags, (tuple, list)) else ()
            if any(tag not in covered_intents for tag in tags):
                next_index = index
                break
        mention = remaining.pop(next_index)
        selected.append(mention)
        tags = mention.metadata.get("intent_tags", ())
        if isinstance(tags, (tuple, list)):
            covered_intents.update(str(tag) for tag in tags)
    return selected


def _inject_missing_sources(
    selected: list[CleanMention],
    ranked_mentions: list[CleanMention],
    missing_sources: set[str],
) -> list[CleanMention]:
    updated = selected[:]
    for source in sorted(missing_sources):
        replacement = next(
            (
                mention
                for mention in ranked_mentions
                if mention.source == source and mention.external_id not in {item.external_id for item in updated}
            ),
            None,
        )
        if replacement is None:
            continue
        if len(updated) >= _MAX_SELECTED_MENTIONS:
            updated[-1] = replacement
        else:
            updated.append(replacement)
    return _rank_mentions(updated)[:_MAX_SELECTED_MENTIONS]


def _fill_to_minimum(
    selected: list[CleanMention],
    ranked_mentions: list[CleanMention],
    minimum_count: int,
) -> list[CleanMention]:
    updated = selected[:]
    selected_ids = {mention.external_id for mention in updated}
    for mention in ranked_mentions:
        if len(updated) >= minimum_count:
            break
        if mention.external_id in selected_ids:
            continue
        updated.append(mention)
        selected_ids.add(mention.external_id)
    return _rank_mentions(updated)[:_MAX_SELECTED_MENTIONS]


def _is_question_like(original_text: str, clean_text: str) -> bool:
    lowered_original = original_text.lower()
    return "?" in original_text or lowered_original.startswith(("should", "which", "what", "is", "are", "can"))


def _has_problem_or_uncertainty(clean_text: str) -> bool:
    markers = (
        "tight",
        "loose",
        "issue",
        "problem",
        "uncertain",
        "not sure",
        "heavy",
        "return it",
        "verify",
        "legit check",
        "concern",
    )
    return any(marker in clean_text for marker in markers)
