"""Verification tests for TTFT Latency ML model and deterministic Carbon/Water calculator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.impact_calculator import (
    PROVENANCE_CARBON,
    PROVENANCE_ENERGY,
    PROVENANCE_WATER_SITE,
    PROVENANCE_WATER_SOURCE,
    compute_impacts_dataframe,
    compute_impacts_row,
)

ROOT = Path(__file__).resolve().parents[1]


def test_impact_calculator_matches_ground_truth_physics() -> None:
    df = (
        pd.read_parquet(ROOT / "data" / "processed" / "environmental_clean.parquet")
        .dropna(subset=["Mean Combined Energy (Wh)"])
        .head(50)
    )
    e = df["Mean Combined Energy (Wh)"]
    out = compute_impacts_dataframe(df, e, e * 0.9, e * 1.1)

    assert np.allclose(out["pred_carbon_gco2e"], df["Mean Combined Carbon (gCO2e)"], atol=1e-6)
    assert np.allclose(out["pred_water_site_ml"], df["Mean Combined Water (Site, mL)"], atol=1e-6)
    assert np.allclose(out["pred_water_source_ml"], df["Mean Combined Water (Source, mL)"], atol=1e-6)
    assert np.allclose(
        out["pred_water_total_ml"],
        df["Mean Combined Water (Site & Source, mL)"],
        atol=1e-6,
    )
    assert (out["provenance_carbon"] == PROVENANCE_CARBON).all()
    assert (out["provenance_energy"] == PROVENANCE_ENERGY).all()
    assert (out["provenance_water_site"] == PROVENANCE_WATER_SITE).all()
    assert (out["provenance_water_source"] == PROVENANCE_WATER_SOURCE).all()

    single = compute_impacts_row(
        energy_wh=10.0,
        energy_low_wh=9.0,
        energy_high_wh=11.0,
        cif=0.35,
        wue_site=0.3,
        wue_source=3.1,
        pue=1.1,
    )
    assert np.isclose(single.carbon_gco2e, 3.5)
    assert np.isclose(single.water_site_ml, 3.0 / 1.1)
    assert np.isclose(single.water_source_ml, 31.0)
    assert np.isclose(single.water_total_ml, (3.0 / 1.1) + 31.0)
