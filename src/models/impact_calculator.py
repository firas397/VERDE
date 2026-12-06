"""Deterministic Carbon and Water (Site/Source) impact calculator.

Verified in Phase 1 to < 8e-8 max absolute error against dataset formulas:
- Carbon (gCO2e)              = CIF * Energy (Wh)
- Water (Site, mL)            = WUE (Site) * Energy (Wh) / PUE
- Water (Source, mL)          = WUE (Source) * Energy (Wh)
- Water (Site & Source, mL)   = Water (Site, mL) + Water (Source, mL)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PROVENANCE_ENERGY = "snapshot_derived_estimate_not_metered"
PROVENANCE_CARBON = "calculated_from_snapshot_energy_estimate_and_documented_CIF"
PROVENANCE_WATER_SITE = "calculated_from_snapshot_energy_estimate_and_documented_WUE_site_PUE"
PROVENANCE_WATER_SOURCE = "calculated_from_snapshot_energy_estimate_and_documented_WUE_source"
PROVENANCE_WATER_COMBINED = "calculated_sum_of_site_and_source_water"


@dataclass(frozen=True)
class ImpactEstimate:
    energy_wh: float
    energy_low_wh: float
    energy_high_wh: float
    carbon_gco2e: float
    carbon_high_gco2e: float
    water_site_ml: float
    water_site_high_ml: float
    water_source_ml: float
    water_source_high_ml: float
    water_total_ml: float
    water_total_high_ml: float


def compute_impacts_row(
    energy_wh: float,
    energy_low_wh: float,
    energy_high_wh: float,
    cif: float,
    wue_site: float,
    wue_source: float,
    pue: float,
) -> ImpactEstimate:
    """Compute Carbon and separate Site/Source Water estimates for one candidate."""
    if pue <= 0:
        raise ValueError(f"PUE must be positive, got {pue}")

    e = max(0.0, float(energy_wh))
    e_lo = max(0.0, float(energy_low_wh))
    e_hi = max(0.0, float(energy_high_wh))

    carbon = cif * e
    carbon_hi = cif * e_hi

    w_site = (wue_site * e) / pue
    w_site_hi = (wue_site * e_hi) / pue

    w_source = wue_source * e
    w_source_hi = wue_source * e_hi

    return ImpactEstimate(
        energy_wh=e,
        energy_low_wh=e_lo,
        energy_high_wh=e_hi,
        carbon_gco2e=carbon,
        carbon_high_gco2e=carbon_hi,
        water_site_ml=w_site,
        water_site_high_ml=w_site_hi,
        water_source_ml=w_source,
        water_source_high_ml=w_source_hi,
        water_total_ml=w_site + w_source,
        water_total_high_ml=w_site_hi + w_source_hi,
    )


def compute_impacts_dataframe(
    candidates_df: pd.DataFrame,
    energy_pred: np.ndarray | pd.Series,
    energy_low: np.ndarray | pd.Series,
    energy_high: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Vectorized Carbon and Water (Site/Source) derivation for candidate tables."""
    e = np.clip(np.asarray(energy_pred, dtype=float), 0.0, None)
    e_lo = np.clip(np.asarray(energy_low, dtype=float), 0.0, None)
    e_hi = np.clip(np.asarray(energy_high, dtype=float), 0.0, None)

    cif = candidates_df["CIF"].to_numpy(dtype=float)
    wue_site = candidates_df["WUE (Site)"].to_numpy(dtype=float)
    wue_source = candidates_df["WUE (Source)"].to_numpy(dtype=float)
    pue = candidates_df["PUE"].to_numpy(dtype=float)

    if np.any(pue <= 0):
        raise ValueError("All PUE values must be strictly positive.")

    w_site = (wue_site * e) / pue
    w_site_hi = (wue_site * e_hi) / pue
    w_source = wue_source * e
    w_source_hi = wue_source * e_hi

    out = pd.DataFrame(index=candidates_df.index)
    out["pred_energy_wh"] = e
    out["pred_energy_low_wh"] = e_lo
    out["pred_energy_high_wh"] = e_hi
    out["pred_carbon_gco2e"] = cif * e
    out["pred_carbon_high_gco2e"] = cif * e_hi
    out["pred_water_site_ml"] = w_site
    out["pred_water_site_high_ml"] = w_site_hi
    out["pred_water_source_ml"] = w_source
    out["pred_water_source_high_ml"] = w_source_hi
    out["pred_water_total_ml"] = w_site + w_source
    out["pred_water_total_high_ml"] = w_site_hi + w_source_hi

    out["provenance_energy"] = PROVENANCE_ENERGY
    out["provenance_carbon"] = PROVENANCE_CARBON
    out["provenance_water_site"] = PROVENANCE_WATER_SITE
    out["provenance_water_source"] = PROVENANCE_WATER_SOURCE
    out["provenance_water_total"] = PROVENANCE_WATER_COMBINED
    return out
