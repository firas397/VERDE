"""Train and evaluate the TTFT Latency ML predictor (First AnswerToken (s))."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.features.config import TARGET_LATENCY_COL
from src.models.tabular_trainer import train_and_evaluate_target


def run_train_latency(project_root: Path | None = None) -> dict[str, Any]:
    return train_and_evaluate_target(
        target_col=TARGET_LATENCY_COL,
        artifact_stem="latency_model",
        report_prefix="latency_",
        unit_label="s",
        project_root=project_root,
    )


if __name__ == "__main__":
    run_train_latency()
