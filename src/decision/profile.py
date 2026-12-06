"""Typed prompt profile shared by analysis, UI overrides, and selection."""

from __future__ import annotations

from dataclasses import dataclass, replace

PROFILE_DOMAINS = frozenset({
    "coding",
    "math",
    "science",
    "writing",
    "summarization",
    "reasoning",
    "general",
    "uncertain",
})
REASONING_NEEDS = frozenset({"any", "low", "medium", "high", "uncertain"})
PROMPT_LENGTH_BUCKETS = frozenset({"Short", "Medium", "Long", "Extra Long"})
OUTPUT_LENGTH_BUCKETS = frozenset({"short", "medium", "long", "uncertain"})
SELECTION_HEADS = ("domain", "reasoning_need")


@dataclass(frozen=True)
class PromptProfile:
    domain: str
    reasoning_need: str
    length_bucket: str
    expected_output_length_bucket: str
    confidence: float | None
    head_confidence: dict[str, float]
    uncertain_fields: tuple[str, ...] = ()
    manual_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.domain not in PROFILE_DOMAINS:
            raise ValueError(f"Unsupported profile domain: {self.domain!r}")
        if self.reasoning_need not in REASONING_NEEDS:
            raise ValueError(f"Unsupported reasoning need: {self.reasoning_need!r}")
        if self.length_bucket not in PROMPT_LENGTH_BUCKETS:
            raise ValueError(f"Unsupported prompt length bucket: {self.length_bucket!r}")
        if self.expected_output_length_bucket not in OUTPUT_LENGTH_BUCKETS:
            raise ValueError(
                "Unsupported expected output length bucket: "
                f"{self.expected_output_length_bucket!r}"
            )
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Profile confidence must be between 0 and 1.")


def apply_manual_overrides(
    profile: PromptProfile,
    *,
    domain: str | None = None,
    reasoning_need: str | None = None,
    expected_output_length_bucket: str | None = None,
) -> PromptProfile:
    """Apply explicit user values without overwriting other analyzer fields."""
    updates: dict[str, str] = {}
    manual = set(profile.manual_fields)
    if domain is not None:
        updates["domain"] = domain
        manual.add("domain")
    if reasoning_need is not None:
        updates["reasoning_need"] = reasoning_need
        manual.add("reasoning_need")
    if expected_output_length_bucket is not None:
        updates["expected_output_length_bucket"] = expected_output_length_bucket
        manual.add("expected_output_length_bucket")

    overridden = replace(profile, **updates)
    uncertain = tuple(
        field for field in overridden.uncertain_fields if field not in manual
    )
    remaining_confidences = [
        profile.head_confidence[field]
        for field in SELECTION_HEADS
        if field not in manual and field in profile.head_confidence
    ]
    return replace(
        overridden,
        confidence=min(remaining_confidences) if remaining_confidences else None,
        uncertain_fields=uncertain,
        manual_fields=tuple(sorted(manual)),
    )


def effective_selection_values(profile: PromptProfile) -> tuple[str, str]:
    """Return explicit conservative values for uncertain selection fields."""
    domain = "general" if profile.domain == "uncertain" else profile.domain
    reasoning_need = "high" if profile.reasoning_need == "uncertain" else profile.reasoning_need
    return domain, reasoning_need


def effective_quality_ratio(
    base_ratio: float,
    profile: PromptProfile,
    uncertainty_slope: float = 0.10,
) -> float:
    """Raise the quality floor monotonically as automatic profile confidence falls."""
    if not 0.0 <= base_ratio <= 1.0:
        raise ValueError("base_ratio must be between 0 and 1.")
    if uncertainty_slope < 0.0:
        raise ValueError("uncertainty_slope cannot be negative.")
    if profile.confidence is None:
        return base_ratio
    return min(1.0, base_ratio + uncertainty_slope * (1.0 - profile.confidence))
