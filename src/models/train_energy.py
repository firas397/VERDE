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
    comp_df = pd.read_csv(reports_dir / "model_comparison.csv")
    unc_df = pd.read_csv(reports_dir / "uncertainty_calibration.csv")
    horizon_summary = pd.DataFrame(metadata["rolling_backtest_mean_by_horizon"])
    test_bounds = metadata["split_bounds"]["test"]
    test_val_table = comp_df[comp_df["split"] == "test"][
        ["feature_set", "model", "mae", "rmse", "r2", "mdape_pct"]
    ].head(8)

    model_card = f"""# VERDE — Environmental Energy Model Card (Phase 3)

## Target & Features
- **Target:** `{TARGET_ENERGY_COL}` (Wh per request)
- **Selected Model:** `{metadata['chosen_model']}`
- **ML beats naïve historical baseline (val / test):** `{metadata['ml_beats_baseline_val']}` / `{metadata['ml_beats_baseline_test']}`
- **Leakage Policy:** Strictly excluded power draw, GPU utilization, same-row latency/throughput, Carbon/Water deterministic formulas, and billion-prompt projections. Causal lag features use strictly `< SnapshotDate` observations only.

## Chronological Split Results (Untouched Test: {test_bounds[0]} → {test_bounds[1]})
{df_to_markdown(test_val_table)}

## Rolling-Origin Temporal Backtest Mean (Horizons +30/+60/+90d)
{df_to_markdown(horizon_summary)}

## Predictive Uncertainty (90% Split-Conformal by Prompt Length on Test)
{df_to_markdown(unc_df[unc_df["segment_by"].isin(["ALL", "length"])])}

## Known Limits
- Energy in the underlying dataset is modeled from hardware power, utilization, and request duration, not metered directly per API call.
- Conformal intervals quantify empirical residual spread on historical snapshots, not a universal guarantee under sudden infrastructure changes.
"""
    (reports_dir / "model_card.md").write_text(model_card, encoding="utf-8")
    return metadata


if __name__ == "__main__":
    run_phase3()
