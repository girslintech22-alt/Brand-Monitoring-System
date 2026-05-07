"""Reddit ingestion adapter."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from core.logging import get_logger
from core.schemas import BrandMention

logger = get_logger(__name__)

Transport = Callable[[str, dict[str, str], float], bytes]
MAX_POSTS = 80


def _default_transport(url: str, headers: dict[str, str], timeout: float) -> bytes:
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        return response.read()


class RedditClient:
    """Fetch Reddit posts by keyword and map them to ``BrandMention`` objects."""

    def __init__(
        self,
        *,
        base_url: str = "https://www.reddit.com",
        user_agent: str = "brand-monitoring-agent/0.1",
        timeout: float = 10.0,
        transport: Transport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent
        self.timeout = timeout
        self._transport = transport or _default_transport

    def search(self, keyword: str, limit: int = 25) -> list[BrandMention]:
        """Search Reddit posts for a keyword.

        Args:
            keyword: Search phrase. Empty or whitespace-only values return no mentions.
            limit: Maximum number of posts to request.

        Returns:
            A list of ``BrandMention`` objects. Failures are logged and converted
            to an empty list so ingestion does not crash the pipeline.
        """

        keyword = keyword.strip()
        if not keyword:
            logger.warning("Reddit search skipped because keyword is empty")
            return []
        if limit < 1:
            logger.warning("Reddit search skipped because limit is invalid: %s", limit)
            return []
        limit = min(limit, MAX_POSTS)

        url = self._build_search_url(keyword, limit)
        headers = {"User-Agent": self.user_agent}

        try:
            payload = self._transport(url, headers, self.timeout)
            decoded = json.loads(payload.decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            logger.error("Reddit API request failed for keyword '%s': %s", keyword, exc)
            return []
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.error("Reddit API returned malformed JSON for keyword '%s': %s", keyword, exc)
            return []

        return self._parse_response(decoded)

    def _build_search_url(self, keyword: str, limit: int) -> str:
        query = urlencode({"q": keyword, "limit": limit, "sort": "new"})
        return f"{self.base_url}/search.json?{query}"

    def _parse_response(self, payload: Any) -> list[BrandMention]:
        if not isinstance(payload, dict):
            logger.error("Reddit API response is not an object")
            return []

        data = payload.get("data")
        if not isinstance(data, dict):
            logger.error("Reddit API response missing data object")
            return []

        children = data.get("children")
        if not isinstance(children, list):
            logger.error("Reddit API response missing children list")
            return []

        mentions: list[BrandMention] = []
        for child in children:
            mention = self._parse_child(child)
            if mention is not None:
                mentions.append(mention)
        return mentions

    def _parse_child(self, child: Any) -> BrandMention | None:
        if not isinstance(child, dict):
            logger.error("Skipping malformed Reddit child that is not an object")
            return None

        post = child.get("data")
        if not isinstance(post, dict):
            logger.error("Skipping malformed Reddit child without data object")
            return None

        try:
            external_id = str(post["id"]).strip()
            title = str(post.get("title", "")).strip()
            body = str(post.get("selftext", "")).strip()
            created_at = datetime.fromtimestamp(float(post["created_utc"]), tz=timezone.utc)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            logger.error("Skipping malformed Reddit post: %s", exc)
            return None

        text = f"{title}\n{body}".strip() if body else title
        if not external_id or not text:
            logger.error("Skipping Reddit post with missing id or text")
            return None

        permalink = post.get("permalink")
        url = f"{self.base_url}{permalink}" if isinstance(permalink, str) else None
        author = post.get("author") if isinstance(post.get("author"), str) else None

        try:
            return BrandMention(
                source="reddit",
                external_id=external_id,
                text=text,
                created_at=created_at,
                url=url,
                author=author,
                metadata={
                    "subreddit": post.get("subreddit"),
                    "score": post.get("score"),
                    "num_comments": post.get("num_comments"),
                    "reddit_fullname": child.get("kind"),
                },
            )
        except ValueError as exc:
            logger.error("Skipping Reddit post that failed schema validation: %s", exc)
            return None
