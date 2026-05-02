"""Provider-agnostic LLM client with deterministic fallback behavior."""

from __future__ import annotations

from typing import Protocol

from core.logging import get_logger

logger = get_logger(__name__)


class LLMProvider(Protocol):
    """Contract for future LLM providers."""

    name: str

    def generate(self, prompt: str) -> str:
        """Generate text for a prompt or raise on failure."""


class MockLLMProvider:
    """Simple configurable provider for tests and local development."""

    def __init__(self, name: str, response: str | None = None, should_fail: bool = False) -> None:
        self.name = name
        self.response = response
        self.should_fail = should_fail
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.should_fail:
            raise RuntimeError(f"{self.name} failed")
        return self.response or ""


class LLMClient:
    """Try LLM providers in order and return the first successful response."""

    def __init__(self, providers: list[LLMProvider]) -> None:
        self.providers = tuple(providers)

    def generate_with_fallback(self, prompt: str, fallback_text: str) -> str:
        """Return first non-empty provider response, or fallback text if all fail."""

        if not prompt.strip():
            return fallback_text

        for provider in self.providers:
            try:
                response = provider.generate(prompt)
            except Exception as exc:
                logger.error("LLM provider '%s' failed: %s", provider.name, exc)
                continue

            cleaned_response = response.strip()
            if cleaned_response:
                return cleaned_response

            logger.error("LLM provider '%s' returned an empty response", provider.name)

        return fallback_text
