"""Inference for calibrated prompt-profile heads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.decision.profile import PromptProfile

SELECTION_HEADS = ("domain", "reasoning_need")
UNCERTAIN = "uncertain"


def load_prompt_analyzer(path: Path | None = None) -> dict[str, Any]:
    artifact_path = path or Path(__file__).resolve().parents[2] / "artifacts" / "prompt_analyzer.joblib"
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Prompt analyzer artifact not found at {artifact_path}. "
            "Run python -m src.models.train_prompt_analyzer first."
        )
    bundle = joblib.load(artifact_path)
    if bundle.get("format_version") != 1 or "heads" not in bundle:
        raise ValueError(f"Unsupported prompt analyzer artifact: {artifact_path}")
    return bundle


def _temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    probs = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
    logits = np.log(probs) / max(float(temperature), 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def analyze_prompt(
    prompt: str,
    prompt_length_bucket: str,
    bundle: dict[str, Any] | None = None,
) -> PromptProfile:
    if not prompt.strip():
        raise ValueError("Cannot analyze an empty prompt.")
    analyzer = bundle or load_prompt_analyzer()

    values: dict[str, str] = {}
    confidences: dict[str, float] = {}
    uncertain: list[str] = []

    for head_name in ("domain", "reasoning_need", "expected_output_length_bucket"):
        head = analyzer["heads"].get(head_name)
        if not head or not head.get("enabled", False):
            values[head_name] = UNCERTAIN
            confidences[head_name] = 0.0
            uncertain.append(head_name)
            continue

        model = head["model"]
        probabilities = model.predict_proba([prompt])
        calibrated = _temperature_scale(probabilities, head["temperature"])[0]
        best_idx = int(np.argmax(calibrated))
        confidence = float(calibrated[best_idx])
        confidences[head_name] = confidence
        if confidence < float(head["confidence_threshold"]):
            values[head_name] = UNCERTAIN
            uncertain.append(head_name)
        else:
            values[head_name] = str(model.classes_[best_idx])

    selection_confidences = [confidences[name] for name in SELECTION_HEADS]
    return PromptProfile(
        domain=values["domain"],
        reasoning_need=values["reasoning_need"],
        length_bucket=prompt_length_bucket,
        expected_output_length_bucket=values["expected_output_length_bucket"],
        confidence=min(selection_confidences) if selection_confidences else None,
        head_confidence=confidences,
        uncertain_fields=tuple(uncertain),
    )
