from __future__ import annotations

from src.decision.profile import (
    PromptProfile,
    apply_manual_overrides,
    effective_quality_ratio,
    effective_selection_values,
)


def test_uncertain_profile_uses_conservative_selection_and_raises_quality_floor() -> None:
    profile = PromptProfile(
        domain="uncertain",
        reasoning_need="uncertain",
        length_bucket="Short",
        expected_output_length_bucket="uncertain",
        confidence=0.25,
        head_confidence={"domain": 0.4, "reasoning_need": 0.25},
        uncertain_fields=("domain", "reasoning_need", "expected_output_length_bucket"),
    )

    assert effective_selection_values(profile) == ("general", "high")
    assert effective_quality_ratio(0.8, profile) == 0.875


def test_manual_overrides_clear_only_their_uncertainty() -> None:
    profile = PromptProfile(
        domain="uncertain",
        reasoning_need="uncertain",
        length_bucket="Medium",
        expected_output_length_bucket="uncertain",
        confidence=0.3,
        head_confidence={
            "domain": 0.3,
            "reasoning_need": 0.6,
            "expected_output_length_bucket": 0.2,
        },
        uncertain_fields=("domain", "reasoning_need", "expected_output_length_bucket"),
    )

    overridden = apply_manual_overrides(
        profile,
        domain="coding",
        reasoning_need="medium",
        expected_output_length_bucket="long",
    )

    assert overridden.domain == "coding"
    assert overridden.reasoning_need == "medium"
    assert overridden.expected_output_length_bucket == "long"
    assert overridden.uncertain_fields == ()
    assert overridden.confidence is None
