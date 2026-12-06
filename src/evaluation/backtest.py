"""Rolling-origin temporal backtesting and conformal uncertainty evaluation."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics
from src.features.config import TARGET_ENERGY_COL
from src.features.splits import iter_rolling_origins
from src.models.baselines import HistoricalGroupBaseline


def run_rolling_origin_backtest(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_factory: Callable[[], object],
    model_label: str,
    target_col: str = TARGET_ENERGY_COL,
    min_train_days: int = 120,
    step_days: int = 30,
    horizons: tuple[int, ...] = (30, 60, 90),
) -> pd.DataFrame:
    """Evaluate baseline vs ML model across rolling origins at +30/+60/+90d horizons."""
    rows = []
    for origin, horizon, train_df, eval_df in iter_rolling_origins(
        df,
        min_train_days=min_train_days,
        step_days=step_days,
        horizons=horizons,
    ):
        X_tr = train_df[feature_cols]
        y_tr = train_df[target_col].to_numpy()
        X_ev = eval_df[feature_cols]
        y_ev = eval_df[target_col].to_numpy()

        # Baseline (median)
        base_med = HistoricalGroupBaseline(agg="median").fit(train_df, y_tr)
        pred_base = np.clip(base_med.predict(eval_df), 0.0, None)

        # ML model trained strictly on data <= origin
        ml_est = model_factory()
        ml_est.fit(X_tr, y_tr)
        pred_ml = np.clip(ml_est.predict(X_ev), 0.0, None)

        for name, preds in [("Baseline-Median", pred_base), (model_label, pred_ml)]:
            m_all = regression_metrics(y_ev, preds)
            rows.append({
                "origin_date": str(origin.date()),
                "horizon_days": int(horizon),
                "length": "ALL",
                "model": name,
                **m_all,
            })
            for length_val, idx in eval_df.groupby("length").groups.items():
                pos = eval_df.index.get_indexer(idx)
                m_len = regression_metrics(y_ev[pos], preds[pos])
                rows.append({
                    "origin_date": str(origin.date()),
                    "horizon_days": int(horizon),
                    "length": str(length_val),
                    "model": name,
                    **m_len,
                })

    return pd.DataFrame(rows)


def calibrate_length_conformal_quantiles(
    val_df: pd.DataFrame,
    y_val_true: np.ndarray,
    y_val_pred: np.ndarray,
    alpha_low: float = 0.05,
    alpha_high: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Compute signed residual quantiles per prompt length on validation set only."""
    residuals = np.asarray(y_val_true, dtype=float) - np.asarray(y_val_pred, dtype=float)
    work = pd.DataFrame({"length": val_df["length"].to_numpy(), "res": residuals})

    quantiles: dict[str, dict[str, float]] = {
        "__global__": {
            "q_low": float(np.quantile(residuals, alpha_low)),
            "q_high": float(np.quantile(residuals, alpha_high)),
        }
    }
    for length_val, grp in work.groupby("length"):
        r = grp["res"].to_numpy()
        quantiles[str(length_val)] = {
            "q_low": float(np.quantile(r, alpha_low)),
            "q_high": float(np.quantile(r, alpha_high)),
        }
    return quantiles


def apply_conformal_intervals(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    quantiles: dict[str, dict[str, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply calibrated residual quantiles per length, clipped at >= 0 Wh."""
    yp = np.asarray(y_pred, dtype=float)
    lo = np.empty_like(yp)
    hi = np.empty_like(yp)
    glob = quantiles["__global__"]

    for i, (pred, length_val) in enumerate(zip(yp, df["length"].to_numpy())):
        q = quantiles.get(str(length_val), glob)
        lo[i] = max(0.0, pred + q["q_low"])
        hi[i] = max(0.0, pred + q["q_high"])
    return lo, hi


def evaluate_uncertainty_coverage(
    test_df: pd.DataFrame,
    y_test_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> pd.DataFrame:
    """Measure empirical coverage and mean interval width overall, by length, and by Company."""
    yt = np.asarray(y_test_true, dtype=float)
    covered = (yt >= lo) & (yt <= hi)
    width = hi - lo

    rows = [{
        "segment_by": "ALL",
        "segment_value": "ALL",
        "n": int(len(yt)),
        "empirical_coverage": float(np.mean(covered)),
        "mean_width_wh": float(np.mean(width)),
        "median_width_wh": float(np.median(width)),
    }]

    work = pd.DataFrame({
        "length": test_df["length"].to_numpy(),
        "Company": test_df["Company"].to_numpy(),
        "covered": covered,
        "width": width,
    })
    for seg_col in ("length", "Company"):
        for seg_val, grp in work.groupby(seg_col, sort=True):
            rows.append({
                "segment_by": seg_col,
                "segment_value": str(seg_val),
                "n": int(len(grp)),
                "empirical_coverage": float(grp["covered"].mean()),
                "mean_width_wh": float(grp["width"].mean()),
                "median_width_wh": float(grp["width"].median()),
            })
    return pd.DataFrame(rows)
