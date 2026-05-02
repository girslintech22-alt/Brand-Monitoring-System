"""Generate deterministic product insights from agent signals."""

from __future__ import annotations

from core.schemas import AnomalySignal, Insight


def generate_insights(signal: AnomalySignal) -> tuple[Insight, ...]:
    """Convert an agent signal into concise, structured insights."""

    keywords = signal.metrics.keywords[:3]
    keyword_text = _keyword_text(signal)

    if not signal.should_trigger_action:
        return (
            Insight(
                what_happened="Brand conversation is within normal bounds.",
                why_it_happened=keyword_text,
                recommendation="Continue monitoring; no immediate action is required.",
                severity=signal.severity,
                supporting_keywords=keywords,
            ),
        )

    if signal.severity == "low":
        recommendation = "Review recent mentions and watch for continued negative movement."
    elif signal.severity == "medium":
        recommendation = "Have the brand or support owner review the top themes today."
    elif signal.severity == "high":
        recommendation = "Prepare a response plan and route the top complaint themes to the owning team."
    else:
        recommendation = "Escalate to PR and customer support leads immediately with the top complaint themes."

    return (
        Insight(
            what_happened="Negative sentiment crossed the alert threshold.",
            why_it_happened=keyword_text,
            recommendation=recommendation,
            severity=signal.severity,
            supporting_keywords=keywords,
        ),
    )


def _keyword_text(signal: AnomalySignal) -> str:
    terms = [keyword.term for keyword in signal.metrics.keywords[:3]]
    if terms:
        return f"{signal.reason} Top themes: {', '.join(terms)}."
    return signal.reason
