"""YouTube ingestion adapter with bounded video and comment fetch sizes."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError

from core.logging import get_logger
from core.schemas import BrandMention

logger = get_logger(__name__)

Transport = Callable[[str, dict[str, str], float], bytes]
MAX_VIDEOS = 8
MAX_COMMENTS_PER_VIDEO = 8


class YouTubeClient:
    """Fetch YouTube videos and comments for a keyword from a transport stub."""

    def __init__(
        self,
        *,
        base_url: str = "https://www.youtube.com",
        timeout: float = 10.0,
        transport: Transport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport or self._unsupported_transport

    def search(
        self,
        keyword: str,
        *,
        video_limit: int = MAX_VIDEOS,
        comments_per_video: int = MAX_COMMENTS_PER_VIDEO,
    ) -> list[BrandMention]:
        keyword = keyword.strip()
        if not keyword:
            logger.warning("YouTube search skipped because keyword is empty")
            return []

        bounded_video_limit = min(max(video_limit, 1), MAX_VIDEOS)
        bounded_comments = min(max(comments_per_video, 0), MAX_COMMENTS_PER_VIDEO)

        try:
            payload = self._transport(
                f"search:{keyword}",
                {"X-Video-Limit": str(bounded_video_limit)},
                self.timeout,
            )
            decoded = json.loads(payload.decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            logger.error("YouTube API request failed for keyword '%s': %s", keyword, exc)
            return []
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.error("YouTube API returned malformed JSON for keyword '%s': %s", keyword, exc)
            return []

        return self._parse_response(decoded, bounded_video_limit, bounded_comments)

    def _parse_response(
        self,
        payload: Any,
        video_limit: int,
        comments_per_video: int,
    ) -> list[BrandMention]:
        if not isinstance(payload, dict):
            logger.error("YouTube API response is not an object")
            return []

        videos = payload.get("videos")
        if not isinstance(videos, list):
            logger.error("YouTube API response missing videos list")
            return []

        mentions: list[BrandMention] = []
        for video in videos[:video_limit]:
            mentions.extend(self._parse_video(video, comments_per_video))
        return mentions

    def _parse_video(self, video: Any, comments_per_video: int) -> list[BrandMention]:
        if not isinstance(video, dict):
            return []

        video_id = video.get("id")
        title = video.get("title")
        description = video.get("description", "")
        published_at = self._parse_timestamp(video.get("published_at"))
        if not isinstance(video_id, str) or not isinstance(title, str) or published_at is None:
            return []

        mentions = [
            BrandMention(
                source="youtube",
                external_id=video_id,
                text=f"{title}\n{description}".strip(),
                created_at=published_at,
                url=f"{self.base_url}/watch?v={video_id}",
                author=video.get("channel") if isinstance(video.get("channel"), str) else None,
                metadata={
                    "like_count": video.get("like_count"),
                    "comment_count": video.get("comment_count"),
                    "view_count": video.get("view_count"),
                    "content_type": "video",
                },
            )
        ]

        comments = self._fetch_comments(video, comments_per_video)
        logger.info("YouTube video %s fetched %s comments before filtering", video_id, len(comments))
        for comment in comments[:comments_per_video]:
            parsed_comment = self._parse_comment(video_id, title, comment)
            if parsed_comment is not None:
                mentions.append(parsed_comment)
        return mentions

    def _fetch_comments(self, video: dict[str, Any], comments_per_video: int) -> list[dict[str, Any]]:
        inline_comments = video.get("comments")
        if isinstance(inline_comments, list):
            return [comment for comment in inline_comments if isinstance(comment, dict)][:comments_per_video]

        video_id = video.get("id")
        if not isinstance(video_id, str):
            return []

        try:
            payload = self._transport(
                f"comments:{video_id}",
                {"X-Comment-Limit": str(comments_per_video)},
                self.timeout,
            )
            decoded = json.loads(payload.decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.error("YouTube comment fetch failed for video '%s': %s", video_id, exc)
            return []

        if isinstance(decoded, dict):
            comments = decoded.get("comments", [])
            if isinstance(comments, list):
                return [comment for comment in comments if isinstance(comment, dict)][:comments_per_video]
        return []

    def _parse_comment(
        self,
        video_id: str,
        video_title: str,
        comment: Any,
    ) -> BrandMention | None:
        if not isinstance(comment, dict):
            return None
        comment_id = comment.get("id")
        text = comment.get("text")
        published_at = self._parse_timestamp(comment.get("published_at"))
        if not isinstance(comment_id, str) or not isinstance(text, str) or published_at is None:
            return None

        return BrandMention(
            source="youtube",
            external_id=comment_id,
            text=text,
            created_at=published_at,
            url=f"{self.base_url}/watch?v={video_id}&lc={comment_id}",
            author=comment.get("author") if isinstance(comment.get("author"), str) else None,
            metadata={
                "like_count": comment.get("like_count"),
                "reply_count": comment.get("reply_count"),
                "video_id": video_id,
                "video_title": video_title,
                "content_type": "comment",
            },
        )

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if not isinstance(value, str):
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            return None

    @staticmethod
    def _unsupported_transport(keyword: str, headers: dict[str, str], timeout: float) -> bytes:
        raise RuntimeError("YouTube transport is not configured")
