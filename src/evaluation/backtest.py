"""Rolling-origin temporal backtesting and conformal uncertainty evaluation."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics
from src.features.config import DATE_COL, TARGET_ENERGY_COL, TARGET_LATENCY_COL
from src.features.splits import iter_rolling_origins
from src.models.baselines import PersistenceBaseline


_FORECAST_LAG_COLUMNS = {
    "prior_obs_count_model_len",
    "has_prior_obs_model_len",
    "days_since_last_obs_model_len",
    "last_energy_model_len",
    "expanding_mean_energy_model_len",
    "rolling5_mean_energy_model_len",
    "last_ttft_model_len",
    "expanding_mean_ttft_model_len",
    "rolling5_mean_ttft_model_len",
    "last_tps_model_len",
    "last_intel_index_model_len",
}


def _origin_features(
    history: pd.DataFrame,
    targets: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build future inputs only from rows available at the forecast origin."""
    key_cols = ["Model", "API ID", "length"]
    history = history.copy()
    history[DATE_COL] = pd.to_datetime(history[DATE_COL])
    target_info = targets[key_cols + [DATE_COL]].copy().reset_index(drop=True)
    target_info["_target_position"] = np.arange(len(target_info))
    target_info[DATE_COL] = pd.to_datetime(target_info[DATE_COL])

    latest = (
        history.sort_values(DATE_COL)
        .drop_duplicates(key_cols, keep="last")
        .rename(columns={DATE_COL: "_known_date"})
    )
    rows = target_info.merge(latest, on=key_cols, how="inner", validate="many_to_one")
    if rows.empty:
        return pd.DataFrame(columns=feature_cols), targets.iloc[0:0].copy()

    forecast_dates = rows[DATE_COL]
    if "snapshot_dayofweek" in rows:
        rows["snapshot_dayofweek"] = forecast_dates.dt.dayofweek
    if "snapshot_month" in rows:
        rows["snapshot_month"] = forecast_dates.dt.month

    daily = (
        history.groupby([DATE_COL, "Model", "length"], as_index=False)
        .agg(
            _day_energy=(TARGET_ENERGY_COL, "mean"),
            _day_ttft=(TARGET_LATENCY_COL, "mean"),
            _day_tps=("MedianTokens/s", "mean"),
            _day_intel=("Artificial Analysis Intelligence Index", "mean"),
        )
        .sort_values(DATE_COL)
    )
    summaries: dict[tuple[object, object], dict[str, float | int | pd.Timestamp]] = {}
    for (model, length), group in daily.groupby(["Model", "length"], sort=False):
        group = group.sort_values(DATE_COL)
        summaries[(model, length)] = {
            "has_prior_obs_model_len": int(len(group) > 0),
            "prior_obs_count_model_len": int(len(group)),
            "last_date": pd.to_datetime(group[DATE_COL].iloc[-1]),
            "last_energy_model_len": float(group["_day_energy"].iloc[-1]),
            "expanding_mean_energy_model_len": float(group["_day_energy"].mean()),
            "rolling5_mean_energy_model_len": float(group["_day_energy"].tail(5).mean()),
            "last_ttft_model_len": float(group["_day_ttft"].iloc[-1]),
            "expanding_mean_ttft_model_len": float(group["_day_ttft"].mean()),
            "rolling5_mean_ttft_model_len": float(group["_day_ttft"].tail(5).mean()),
            "last_tps_model_len": float(group["_day_tps"].iloc[-1]),
            "last_intel_index_model_len": float(group["_day_intel"].iloc[-1]),
        }

    for index, row in rows.iterrows():
        summary = summaries.get((row["Model"], row["length"]))
        if summary is None:
            continue
        for column in _FORECAST_LAG_COLUMNS:
            if column == "days_since_last_obs_model_len":
                rows.at[index, column] = max(
                    0, (row[DATE_COL] - summary["last_date"]).days
                )
            elif column in summary:
                rows.at[index, column] = summary[column]

    matched_targets = targets.iloc[rows["_target_position"].to_numpy()].reset_index(drop=True)
    return rows[feature_cols].reset_index(drop=True), matched_targets


def run_rolling_origin_backtest(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_factory: Callable[[], object],
    model_label: str,
    target_col: str = TARGET_ENERGY_COL,
    min_train_days: int = 120,
    step_days: int = 30,
    horizons: tuple[int, ...] = (30, 60, 90),
    return_predictions: bool = False,
) -> pd.DataFrame:
    """Evaluate horizon-trained models against persistence, optionally returning row predictions."""
    rows = []
    prediction_rows: list[dict[str, object]] = []
    for origin, horizon, train_df, eval_df in iter_rolling_origins(
        df,
        min_train_days=min_train_days,
        step_days=step_days,
        horizons=horizons,
    ):
        date_values = pd.to_datetime(df[DATE_COL])
        past_origins: list[pd.Timestamp] = []
        prior_origin = pd.to_datetime(df[DATE_COL]).min() + pd.Timedelta(days=min_train_days)
        while prior_origin < origin:
            past_origins.append(prior_origin)
            prior_origin += pd.Timedelta(days=step_days)

        X_train_parts: list[pd.DataFrame] = []
        y_train_parts: list[np.ndarray] = []
        for prior_origin in past_origins:
            target_center = prior_origin + pd.Timedelta(days=horizon)
            if target_center + pd.Timedelta(days=5) > origin:
                continue
            target_rows = df[
                (date_values >= target_center - pd.Timedelta(days=5))
                & (date_values <= target_center + pd.Timedelta(days=5))
                & (date_values <= origin)
            ]
            if target_rows.empty:
                continue
            prior_history = df[date_values <= prior_origin]
            X_part, matched_targets = _origin_features(prior_history, target_rows, feature_cols)
            if matched_targets.empty:
                continue
            X_train_parts.append(X_part)
            y_train_parts.append(matched_targets[target_col].to_numpy(dtype=float))

        X_ev, matched_eval = _origin_features(train_df, eval_df, feature_cols)
        if not X_train_parts or matched_eval.empty:
            continue

        X_tr = pd.concat(X_train_parts, ignore_index=True)
        y_tr = np.concatenate(y_train_parts)
        y_ev = matched_eval[target_col].to_numpy(dtype=float)

        baseline = PersistenceBaseline().fit(train_df, train_df[target_col].to_numpy())
        pred_base = np.clip(baseline.predict(matched_eval), 0.0, None)
        ml_est = model_factory()
        ml_est.fit(X_tr, y_tr)
        pred_ml = np.clip(ml_est.predict(X_ev), 0.0, None)

        for name, preds in [("Baseline-Persistence", pred_base), (model_label, pred_ml)]:
            for idx, prediction in enumerate(preds):
                actual = float(y_ev[idx])
                prediction_rows.append({
                    "origin_date": str(origin.date()),
                    "horizon_days": int(horizon),
                    "length": str(matched_eval["length"].iloc[idx]),
                    "model": name,
                    "actual": actual,
                    "prediction": float(prediction),
                    "residual": actual - float(prediction),
                })
            m_all = regression_metrics(y_ev, preds)
            rows.append({
                "origin_date": str(origin.date()),
                "horizon_days": int(horizon),
                "length": "ALL",
                "model": name,
                **m_all,
            })
            for length_val, idx in matched_eval.groupby("length").groups.items():
                pos = np.asarray(list(idx), dtype=int)
                m_len = regression_metrics(y_ev[pos], preds[pos])
                rows.append({
                    "origin_date": str(origin.date()),
                    "horizon_days": int(horizon),
                    "length": str(length_val),
                    "model": name,
                    **m_len,
                })

    if return_predictions:
        return pd.DataFrame(prediction_rows)
    return pd.DataFrame(rows)


def summarize_horizon_forecasts(predictions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate row forecasts into per-origin, horizon, length, and model metrics."""
    rows = []
    for (origin, horizon, model), group in predictions.groupby(
        ["origin_date", "horizon_days", "model"], sort=True
    ):
        for length, subset in [("ALL", group), *group.groupby("length", sort=True)]:
            metrics = regression_metrics(
                subset["actual"].to_numpy(), subset["prediction"].to_numpy()
            )
            rows.append({
                "origin_date": origin,
                "horizon_days": int(horizon),
                "length": str(length),
                "model": model,
                **metrics,
            })
    return pd.DataFrame(rows)


def calibrate_horizon_intervals(
    predictions: pd.DataFrame,
    calibration_fraction: float = 0.70,
    alpha_low: float = 0.05,
    alpha_high: float = 0.95,
    minimum_calibration_rows: int = 20,
) -> tuple[pd.DataFrame, dict[str, dict[str, dict[str, dict[str, float]]]]]:
    """Calibrate per-horizon residual intervals on earlier origins and evaluate later origins."""
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be between 0 and 1.")
    if minimum_calibration_rows < 1:
        raise ValueError("minimum_calibration_rows must be positive.")
    origins = sorted(predictions["origin_date"].astype(str).unique())
    split = int(len(origins) * calibration_fraction)
    if split < 1 or split >= len(origins):
        raise ValueError("Need at least two rolling origins for interval calibration.")
    calibration_origins = set(origins[:split])
    calibration = predictions[predictions["origin_date"].isin(calibration_origins)]
    evaluation = predictions[~predictions["origin_date"].isin(calibration_origins)]
    if not (calibration["length"] == "Short").any():
        raise ValueError("Short-bucket forecast interval calibration has no calibration rows.")
    if evaluation.empty:
        raise ValueError("No later-origin forecasts are available for interval evaluation.")
    nominal_coverage = alpha_high - alpha_low

    quantiles: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    summary_rows: list[dict[str, float | int | str]] = []
    model_horizon_groups = calibration.groupby(["horizon_days", "model"], sort=True)
    for (horizon, model), calibration_group in model_horizon_groups:
        horizon_key = str(int(horizon))
        quantiles.setdefault(horizon_key, {}).setdefault(str(model), {})

        pooled = calibration_group["residual"].to_numpy(dtype=float)
        if len(pooled) < minimum_calibration_rows:
            continue
        pooled_q = {
            "q_low": float(np.quantile(pooled, alpha_low)),
            "q_high": float(np.quantile(pooled, alpha_high)),
            "calibration_rows": float(len(pooled)),
        }
        quantiles[horizon_key][str(model)]["__pooled__"] = pooled_q

        for length, length_group in calibration_group.groupby("length", sort=True):
            residuals = length_group["residual"].to_numpy(dtype=float)
            if len(residuals) >= minimum_calibration_rows:
                q = {
                    "q_low": float(np.quantile(residuals, alpha_low)),
                    "q_high": float(np.quantile(residuals, alpha_high)),
                    "calibration_rows": float(len(residuals)),
                }
                quantiles[horizon_key][str(model)][str(length)] = q
            elif str(length) == "Short":
                raise ValueError(
                    f"Short-bucket interval calibration needs at least "
                    f"{minimum_calibration_rows} rows for {model} at +{horizon} days."
                )

        eval_group = evaluation[
            (evaluation["horizon_days"] == horizon)
            & (evaluation["model"] == model)
        ]
        for length, test_group in eval_group.groupby("length", sort=True):
            q = quantiles[horizon_key][str(model)].get(
                str(length), quantiles[horizon_key][str(model)]["__pooled__"]
            )
            calibration_bucket = calibration_group[calibration_group["length"] == length]
            predicted = test_group["prediction"].to_numpy(dtype=float)
            actual = test_group["actual"].to_numpy(dtype=float)
            lower = np.maximum(0.0, predicted + q["q_low"])
            upper = np.maximum(0.0, predicted + q["q_high"])
            coverage = float(np.mean((actual >= lower) & (actual <= upper)))
            calibration_origin_end = pd.to_datetime(
                calibration_bucket["origin_date"].max()
                if not calibration_bucket.empty
                else calibration_group["origin_date"].max()
            )
            evaluation_origin_start = pd.to_datetime(test_group["origin_date"].min())
            summary_rows.append({
                "horizon_days": int(horizon),
                "model": str(model),
                "length": str(length),
                "calibration_rows": int(q["calibration_rows"]),
                "evaluation_rows": int(len(test_group)),
                "q_low": q["q_low"],
                "q_high": q["q_high"],
                "nominal_coverage": float(nominal_coverage),
                "empirical_coverage": coverage,
                "coverage_meets_nominal": bool(coverage >= nominal_coverage),
                "mean_interval_width": float(np.mean(upper - lower)),
                "calibration_origin_end": str(calibration_origin_end.date()),
                "evaluation_origin_start": str(evaluation_origin_start.date()),
                "origin_gap_days": int((evaluation_origin_start - calibration_origin_end).days),
            })

    if not any(
        "Short" in model_quantiles
        for horizon_quantiles in quantiles.values()
        for model_quantiles in horizon_quantiles.values()
    ):
        raise ValueError("No Short-bucket horizon interval was calibrated.")
    summary = pd.DataFrame(summary_rows)
    return summary, quantiles


