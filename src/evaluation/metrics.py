"""Regression and segment-level evaluation metrics for Phase 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, R2, MAPE (%), and Median Absolute Percentage Error (%)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(yt - yp)

    # Guard against near-zero denominators for MAPE
    nonzero = np.abs(yt) > 1e-6
    rel_err = np.where(nonzero, abs_err / np.where(nonzero, np.abs(yt), 1.0), np.nan)

    return {
        "n": int(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "r2": float(r2_score(yt, yp)) if len(yt) >= 2 else float("nan"),
        "mape_pct": float(np.nanmean(rel_err) * 100.0),
        "mdape_pct": float(np.nanmedian(rel_err) * 100.0),
    }


def segment_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    segment_cols: tuple[str, ...] = ("length", "Company", "Size"),
) -> pd.DataFrame:
    """Compute metrics broken down by each segment column."""
    work = df.copy()
    work["_y_true"] = np.asarray(y_true, dtype=float)
    work["_y_pred"] = np.asarray(y_pred, dtype=float)

    rows = []
    for seg_col in segment_cols:
        for seg_val, grp in work.groupby(seg_col, sort=True):
            m = regression_metrics(grp["_y_true"], grp["_y_pred"])
            rows.append({"segment_by": seg_col, "segment_value": str(seg_val), **m})
    return pd.DataFrame(rows)
