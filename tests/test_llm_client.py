from __future__ import annotations

from llm.client import LLMClient, MockLLMProvider


def test_llm_client_returns_first_successful_response() -> None:
    first = MockLLMProvider(name="first", response="Improved insight")
    second = MockLLMProvider(name="second", response="Unused insight")
    client = LLMClient([first, second])

    result = client.generate_with_fallback("Improve this insight", "Original insight")

    assert result == "Improved insight"
    assert first.prompts == ["Improve this insight"]
    assert second.prompts == []


def test_llm_client_tries_providers_in_order_after_failure() -> None:
    first = MockLLMProvider(name="first", should_fail=True)
    second = MockLLMProvider(name="second", response="Fallback provider insight")
    client = LLMClient([first, second])

    result = client.generate_with_fallback("Improve this insight", "Original insight")

    assert result == "Fallback provider insight"
    assert first.prompts == ["Improve this insight"]
    assert second.prompts == ["Improve this insight"]


def test_llm_client_falls_back_to_original_if_all_providers_fail() -> None:
    client = LLMClient(
        [
            MockLLMProvider(name="first", should_fail=True),
            MockLLMProvider(name="second", response="   "),
        ]
    )

    result = client.generate_with_fallback("Improve this insight", "Original insight")

    assert result == "Original insight"


def test_llm_client_falls_back_for_empty_prompt() -> None:
    provider = MockLLMProvider(name="provider", response="Should not be used")
    client = LLMClient([provider])

    result = client.generate_with_fallback("   ", "Original insight")

    assert result == "Original insight"
    assert provider.prompts == []


def test_llm_client_without_providers_returns_fallback() -> None:
    client = LLMClient([])

    result = client.generate_with_fallback("Improve this insight", "Original insight")

    assert result == "Original insight"
