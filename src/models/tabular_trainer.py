"""Shared tabular ML training, tuning, uncertainty calibration, and backtest runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor

from src.evaluation.backtest import (
    calibrate_horizon_intervals,
    run_rolling_origin_backtest,
    summarize_horizon_forecasts,
)
from src.evaluation.metrics import regression_metrics, segment_metrics
from src.features.build_features import assert_no_leakage
from src.features.config import (
    CATEGORICAL_METADATA_FEATURES,
    FULL_CAUSAL_FEATURE_COLS,
    STATIC_FEATURE_COLS,
)
from src.features.splits import make_chronological_splits
from src.models.baselines import HistoricalGroupBaseline

CORE_7_FEATURES: list[str] = [
    "Company",
    "Size",
    "Hardware",
    "Host",
    "length",
    "Query Length",
    "ContextWindow",
]


def make_ohe_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_METADATA_FEATURES]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            (
                "num",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
        ],
        remainder="drop",
    )


def make_tree_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_METADATA_FEATURES]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
            ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
        ],
        remainder="drop",
    )


def build_candidate_factories(feature_cols: list[str]) -> dict[str, Callable[[], Pipeline]]:
    """Return hyperparameter candidates to be selected strictly on validation set."""
    candidates: dict[str, Callable[[], Pipeline]] = {}

    for alpha in (1.0, 10.0, 100.0):
        candidates[f"Ridge(alpha={alpha})"] = (
            lambda a=alpha: Pipeline([
                ("prep", make_ohe_preprocessor(feature_cols)),
                ("reg", Ridge(alpha=a)),
            ])
        )

    for depth in (12, 20):
        candidates[f"RandomForest(depth={depth})"] = (
            lambda d=depth: Pipeline([
                ("prep", make_tree_preprocessor(feature_cols)),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=150,
                        max_depth=d,
                        min_samples_leaf=3,
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ])
        )

    for lr, depth in ((0.05, 6), (0.1, 8)):
        candidates[f"HistGB(lr={lr},depth={depth})"] = (
            lambda l=lr, d=depth: Pipeline([
                ("prep", make_tree_preprocessor(feature_cols)),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        learning_rate=l,
                        max_depth=d,
                        max_iter=250,
                        random_state=42,
                    ),
                ),
            ])
        )

    for lr, depth in ((0.05, 5), (0.1, 7)):
        candidates[f"XGBoost(lr={lr},depth={depth})"] = (
            lambda l=lr, d=depth: Pipeline([
                ("prep", make_tree_preprocessor(feature_cols)),
                (
                    "reg",
                    XGBRegressor(
                        n_estimators=300,
                        learning_rate=l,
                        max_depth=d,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ])
        )

    return candidates


def df_to_markdown(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for row in frame.itertuples(index=False, name=None):
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def train_and_evaluate_target(
    target_col: str,
    artifact_stem: str,
    report_prefix: str = "",
    unit_label: str = "Wh",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Train baseline & ML models for a specified leakage-free target column."""
    root = project_root or Path(__file__).resolve().parents[2]
    features_path = root / "data" / "processed" / "features_energy.parquet"
    artifacts_dir = root / "artifacts"
    reports_dir = root / "reports"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(features_path).dropna(subset=[target_col]).copy()
    train_df, val_df, test_df, bounds = make_chronological_splits(df)

    y_train = train_df[target_col].to_numpy()
    y_val = val_df[target_col].to_numpy()
    y_test = test_df[target_col].to_numpy()

    comparison_rows: list[dict[str, Any]] = []
    fitted_baselines: dict[str, HistoricalGroupBaseline] = {}
    for agg in ("mean", "median"):
        name = f"Baseline-{agg.title()}"
        base = HistoricalGroupBaseline(agg=agg).fit(train_df, y_train)
        fitted_baselines[name] = base
        pred_val = np.clip(base.predict(val_df), 0.0, None)
        pred_test = np.clip(base.predict(test_df), 0.0, None)
        comparison_rows.append({"feature_set": "historical_group", "model": name, "split": "val", **regression_metrics(y_val, pred_val)})
        comparison_rows.append({"feature_set": "historical_group", "model": name, "split": "test", **regression_metrics(y_test, pred_test)})

    best_base_val_mae = min(r["mae"] for r in comparison_rows if r["split"] == "val")

    feature_sets: dict[str, list[str]] = {
        "core_7_only": CORE_7_FEATURES,
        "static_metadata": list(STATIC_FEATURE_COLS),
        "full_causal": list(FULL_CAUSAL_FEATURE_COLS),
    }

    best_overall: dict[str, Any] = {"val_mae": float("inf")}

    for fset_name, fcols in feature_sets.items():
        assert_no_leakage(fcols)
        factories = build_candidate_factories(fcols)

        for model_name, factory in factories.items():
            est = factory()
            est.fit(train_df[fcols], y_train)

            pred_val = np.clip(est.predict(val_df[fcols]), 0.0, None)
            m_val = regression_metrics(y_val, pred_val)
            comparison_rows.append({"feature_set": fset_name, "model": model_name, "split": "val", **m_val})

            pred_test = np.clip(est.predict(test_df[fcols]), 0.0, None)
            m_test = regression_metrics(y_test, pred_test)
            comparison_rows.append({"feature_set": fset_name, "model": model_name, "split": "test", **m_test})

            if m_val["mae"] < best_overall["val_mae"]:
                best_overall = {
                    "val_mae": m_val["mae"],
                    "feature_set": fset_name,
                    "feature_cols": fcols,
                    "model_name": model_name,
                    "factory": factory,
                    "pred_test": pred_test,
                    "val_metrics": m_val,
                    "test_metrics": m_test,
                }

    comp_df = pd.DataFrame(comparison_rows).sort_values(["split", "mae"]).reset_index(drop=True)
    comp_df.to_csv(reports_dir / f"{report_prefix}model_comparison.csv", index=False)

    ml_beats_baseline_val = best_overall["val_mae"] < best_base_val_mae
    best_base_test_mae = min(
        r["mae"]
        for r in comparison_rows
        if r["split"] == "test" and r["feature_set"] == "historical_group"
    )
    ml_beats_baseline_test = best_overall["test_metrics"]["mae"] < best_base_test_mae

    if ml_beats_baseline_val:
        chosen_label = f"{best_overall['model_name']} [{best_overall['feature_set']}]"
        chosen_test_pred = best_overall["pred_test"]
    else:
        chosen_label = "Baseline-Median [historical_group]"
        chosen_test_pred = np.clip(fitted_baselines["Baseline-Median"].predict(test_df), 0.0, None)

    seg_df = segment_metrics(test_df, y_test, chosen_test_pred, ("length", "Company", "Size"))
    seg_df.to_csv(reports_dir / f"{report_prefix}segment_errors.csv", index=False)

    forecast_predictions = run_rolling_origin_backtest(
        df=df,
        feature_cols=best_overall["feature_cols"],
        model_factory=best_overall["factory"],
        model_label=best_overall["model_name"],
        target_col=target_col,
        min_train_days=120,
        step_days=30,
        horizons=(30, 60, 90),
        return_predictions=True,
    )
    backtest_df = summarize_horizon_forecasts(forecast_predictions)
    backtest_df.to_csv(reports_dir / f"{report_prefix}temporal_backtest.csv", index=False)
    interval_df, interval_quantiles = calibrate_horizon_intervals(forecast_predictions)
    interval_df.to_csv(
        reports_dir / f"{report_prefix}forecast_interval_calibration.csv",
        index=False,
    )

    horizon_summary = (
        backtest_df[backtest_df["length"] == "ALL"]
        .groupby(["horizon_days", "model"], as_index=False)[["mae", "rmse", "r2"]]
        .mean()
    )
    persistence_mae = (
        horizon_summary[horizon_summary["model"] == "Baseline-Persistence"]
        .set_index("horizon_days")["mae"]
        .to_dict()
    )
    candidate_mae = (
        horizon_summary[horizon_summary["model"] == best_overall["model_name"]]
        .set_index("horizon_days")["mae"]
        .to_dict()
    )
    evaluated_horizons = sorted(horizon_summary["horizon_days"].unique())
    forecast_gate = {
        str(horizon): bool(
            horizon in candidate_mae
            and horizon in persistence_mae
            and candidate_mae[horizon] < persistence_mae[horizon]
        )
        for horizon in evaluated_horizons
    }

    metadata = {
        "target_col": target_col,
        "unit": unit_label,
        "chosen_model": chosen_label,
        "ml_beats_baseline_val": bool(ml_beats_baseline_val),
        "ml_beats_baseline_test": bool(ml_beats_baseline_test),
        "best_baseline_val_mae": float(best_base_val_mae),
        "best_baseline_test_mae": float(best_base_test_mae),
        "best_ml_val_metrics": best_overall["val_metrics"],
        "best_ml_test_metrics": best_overall["test_metrics"],
        "split_bounds": {
            "train": [str(bounds.train_start.date()), str(bounds.train_end.date()), len(train_df)],
            "val": [str(bounds.val_start.date()), str(bounds.val_end.date()), len(val_df)],
            "test": [str(bounds.test_start.date()), str(bounds.test_end.date()), len(test_df)],
        },
        "forecast_interval_quantiles_90": interval_quantiles,
        "forecast_interval_calibration_summary": interval_df.to_dict(orient="records"),
        "horizon_forecast_evidence": {
            "baseline": "Baseline-Persistence",
            "candidate_model": best_overall["model_name"],
            "candidate_beats_persistence_by_horizon": forecast_gate,
            "candidate_retained_for_any_horizon": any(forecast_gate.values()),
        },
        "rolling_backtest_mean_by_horizon": horizon_summary.to_dict(orient="records"),
    }
    (artifacts_dir / f"{artifact_stem}_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[{target_col}] Same-snapshot diagnostic candidate: {chosen_label}")
    print(f"[{target_col}] Horizon gate vs persistence: {forecast_gate}")
    return metadata
