"""Chronological and rolling-origin splitting utilities (no snapshot leakage)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import pandas as pd

from src.features.config import DATE_COL


@dataclass(frozen=True)
class SplitBounds:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_chronological_splits(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitBounds]:
    """Split strictly on SnapshotDate boundaries so identical dates never cross splits."""
    dt = pd.to_datetime(df[DATE_COL])
    daily_counts = dt.value_counts().sort_index()
    cum_frac = daily_counts.cumsum() / daily_counts.sum()

    train_end = cum_frac[cum_frac <= train_frac].index[-1]
    val_end = cum_frac[cum_frac <= (train_frac + val_frac)].index[-1]

    train_df = df[dt <= train_end].copy()
    val_df = df[(dt > train_end) & (dt <= val_end)].copy()
    test_df = df[dt > val_end].copy()

    bounds = SplitBounds(
        train_start=pd.to_datetime(train_df[DATE_COL]).min(),
        train_end=train_end,
        val_start=pd.to_datetime(val_df[DATE_COL]).min(),
        val_end=val_end,
        test_start=pd.to_datetime(test_df[DATE_COL]).min(),
        test_end=pd.to_datetime(test_df[DATE_COL]).max(),
    )
    return train_df, val_df, test_df, bounds


def iter_rolling_origins(
    df: pd.DataFrame,
    min_train_days: int = 120,
    step_days: int = 30,
    horizons: tuple[int, ...] = (30, 60, 90),
    window_half_width_days: int = 5,
) -> Iterator[tuple[pd.Timestamp, int, pd.DataFrame, pd.DataFrame]]:
    """Yield (origin_date, horizon_days, train_df, eval_df) for temporal backtesting."""
    dt = pd.to_datetime(df[DATE_COL])
    min_date = dt.min()
    max_date = dt.max()

    origin = min_date + pd.Timedelta(days=min_train_days)
    max_horizon = max(horizons)

    while origin + pd.Timedelta(days=30) <= max_date:
        train_df = df[dt <= origin]
        for h in horizons:
            target_center = origin + pd.Timedelta(days=h)
            if target_center > max_date:
                continue
            lo = target_center - pd.Timedelta(days=window_half_width_days)
            hi = target_center + pd.Timedelta(days=window_half_width_days)
            eval_df = df[(dt >= lo) & (dt <= hi)]
            if not eval_df.empty:
                yield origin, h, train_df, eval_df
        origin = origin + pd.Timedelta(days=step_days)
        if origin > max_date - pd.Timedelta(days=min(horizons)):
            break
