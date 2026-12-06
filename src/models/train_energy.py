"""Phase 3 training, validation tuning, backtesting, and artifact export for Energy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.features.config import TARGET_ENERGY_COL
from src.models.tabular_trainer import df_to_markdown, train_and_evaluate_target


def run_phase3(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path(__file__).resolve().parents[2]
    metadata = train_and_evaluate_target(
        target_col=TARGET_ENERGY_COL,
        artifact_stem="energy_model",
        report_prefix="",
        unit_label="Wh",
        project_root=root,
    )

    reports_dir = root / "reports"
    interval_df = pd.read_csv(reports_dir / "forecast_interval_calibration.csv")
    horizon_summary = pd.DataFrame(metadata["rolling_backtest_mean_by_horizon"])
    short_intervals = interval_df[interval_df["length"] == "Short"]
    forecast_evidence = metadata["horizon_forecast_evidence"]
    retention = (
        "The candidate beat persistence at one or more horizons."
        if forecast_evidence["candidate_retained_for_any_horizon"]
        else "The candidate did not beat persistence at any tested horizon and is not retained."
    )

    model_card = f"""# VERDE — Environmental Energy Model Card (Phase 3)

## Intended use and provenance
- Energy is a snapshot-derived estimate based on documented infrastructure assumptions, not metered per API call.
- Latency is a reported measurement at the catalog snapshot date.
- The deterministic selector uses dated catalog values and does not load an energy or latency ML artifact.
- Forecast models are evaluated offline only; results do not imply performance outside the reported historical horizon.

## Rolling-origin forecast evaluation (+30/+60/+90 days)
Rows are constructed from observations available at each origin. Each horizon model is trained on prior origin-to-target examples. The baseline is persistence (latest observation available at the same origin), not a historical group median.
Candidate `{forecast_evidence['candidate_model']}`: {retention}

{df_to_markdown(horizon_summary)}

## Prediction intervals
Residual quantiles are calibrated using earlier rolling origins and coverage is evaluated on later origins. Short-bucket results are shown explicitly below; each row reports its calibration and evaluation sample sizes.

{df_to_markdown(short_intervals)}

Intervals summarize historical residual coverage and are not a universal guarantee under source, provider, or infrastructure changes. Snapshot observations are not a live service guarantee.
"""
    (reports_dir / "model_card.md").write_text(model_card, encoding="utf-8")
    return metadata


if __name__ == "__main__":
    run_phase3()
