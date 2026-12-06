"""Phase 1 Exploratory Data Analysis (EDA) figures and HTML summary."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_eda_outputs(
    clean_df: pd.DataFrame,
    data_dict_df: pd.DataFrame,
    quality_checks: dict[str, Any],
    reports_dir: Path,
) -> Path:
    """Create EDA charts and reports/eda_summary.html."""
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Energy distribution by prompt length
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = [x for x in ("Short", "Medium", "Long", "Extra Long") if x in clean_df["length"].unique()]
    sns.boxplot(
        data=clean_df.dropna(subset=["Mean Combined Energy (Wh)"]),
        x="length",
        y="Mean Combined Energy (Wh)",
        order=order,
        showfliers=False,
        ax=ax,
    )
    ax.set_title("Mean Combined Energy (Wh) by Prompt Length (outliers hidden)")
    ax.set_ylabel("Mean Combined Energy (Wh)")
    fig.tight_layout()
    fig.savefig(figures_dir / "energy_by_length.png", dpi=150)
    plt.close(fig)

    # 2. Median energy by company
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    comp_med = (
        clean_df.groupby("Company")["Mean Combined Energy (Wh)"]
        .median()
        .sort_values(ascending=False)
    )
    sns.barplot(x=comp_med.values, y=comp_med.index, ax=ax)
    ax.set_title("Median Mean Combined Energy (Wh) by Company")
    ax.set_xlabel("Median Energy (Wh)")
    fig.tight_layout()
    fig.savefig(figures_dir / "energy_by_company.png", dpi=150)
    plt.close(fig)

    # 3. Non-rectangular panel coverage over time
    fig, ax = plt.subplots(figsize=(9, 4))
    snap_counts = clean_df.groupby("SnapshotDate")["Model"].nunique()
    ax.plot(snap_counts.index, snap_counts.values, linewidth=1.5)
    ax.set_title("Active Unique Models per SnapshotDate (Non-Rectangular Panel)")
    ax.set_ylabel("Unique Models")
    ax.set_xlabel("SnapshotDate")
    fig.tight_layout()
    fig.savefig(figures_dir / "snapshot_coverage.png", dpi=150)
    plt.close(fig)

    # 4. Top correlations with Mean Combined Energy (Wh) (non-causal)
    num_df = clean_df.select_dtypes(include="number")
    energy_corr = (
        num_df.corr(numeric_only=True)["Mean Combined Energy (Wh)"]
        .dropna()
        .drop(labels=["Mean Combined Energy (Wh)"], errors="ignore")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    top_corr = energy_corr.head(15)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(x=top_corr.values, y=top_corr.index, ax=ax)
    ax.set_title("Top 15 Absolute Correlations with Mean Combined Energy (Wh) — Non-Causal")
    ax.set_xlabel("Pearson r")
    fig.tight_layout()
    fig.savefig(figures_dir / "energy_correlations.png", dpi=150)
    plt.close(fig)

    # Family missingness summary table
    family_missing = (
        data_dict_df.groupby("family", as_index=False)
        .agg(
            columns=("column_name", "count"),
            mean_pct_missing_clean=("pct_missing_clean", "mean"),
            max_pct_missing_clean=("pct_missing_clean", "max"),
        )
        .sort_values("mean_pct_missing_clean", ascending=False)
    )

    length_stats = (
        clean_df.groupby("length", as_index=False)["Mean Combined Energy (Wh)"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )

    corr_table = top_corr.reset_index()
    corr_table.columns = ["Feature", "Pearson r with Mean Combined Energy (Wh)"]

    phys = quality_checks["physical_verification"]
    dup = quality_checks["duplicate_audit"]

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>VERDE — Phase 1 EDA & Audit Summary</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2rem auto; max-width: 1100px; color: #1f2937; line-height: 1.5; }}
    h1, h2 {{ color: #0f5132; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 6px 10px; text-align: left; }}
    th {{ background: #f3f4f6; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin: 1rem 0; }}
    .card {{ background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 6px; padding: 0.85rem 1rem; }}
    img {{ max-width: 100%; border: 1px solid #e5e7eb; margin: 0.5rem 0 1.5rem 0; }}
  </style>
</head>
<body>
  <h1>VERDE (GreenProof AI) — Phase 1 Audit & EDA Summary</h1>
  <div class="grid">
    <div class="card"><strong>Raw Shape</strong><br>{quality_checks["raw_shape"][0]:,} rows × {quality_checks["raw_shape"][1]} cols</div>
    <div class="card"><strong>Clean Shape</strong><br>{quality_checks["clean_shape"][0]:,} rows × {quality_checks["clean_shape"][1]} cols</div>
    <div class="card"><strong>Date Range</strong><br>{html.escape(quality_checks["snapshot_date_min"])} → {html.escape(quality_checks["snapshot_date_max"])} ({quality_checks["snapshot_count"]} snapshots)</div>
    <div class="card"><strong>Entities</strong><br>{quality_checks["unique_models"]} models / {quality_checks["unique_api_ids"]} API IDs / {quality_checks["unique_companies"]} companies / {quality_checks["unique_hosts"]} hosts</div>
  </div>

  <h2>1. Duplicate Audit</h2>
  <ul>
    <li>Exact row duplicates: <strong>{dup["exact_duplicate_rows"]}</strong></li>
    <li>Duplicate key groups on (SnapshotDate, Model, length): <strong>{dup["key_duplicate_groups"]}</strong> ({dup["key_duplicate_rows"]} rows)</li>
    <li>Policy: <code>{html.escape(dup["policy"])}</code></li>
  </ul>

  <h2>2. Deterministic Physical Relations Verification</h2>
  <ul>
    <li><code>Carbon - CIF × Energy</code> max abs error: <strong>{phys["carbon_eq_cif_times_energy_max_abs_err"]:.3e}</strong></li>
    <li><code>Water (Source) - WUE (Source) × Energy</code> max abs error: <strong>{phys["water_source_eq_wue_source_times_energy_max_abs_err"]:.3e}</strong></li>
    <li><code>Water (Site) - WUE (Site) × Energy / PUE</code> max abs error: <strong>{phys["water_site_eq_wue_site_times_energy_div_pue_max_abs_err"]:.3e}</strong></li>
    <li><code>Water (Site &amp; Source) - (Site + Source)</code> max abs error: <strong>{phys["water_total_eq_site_plus_source_max_abs_err"]:.3e}</strong></li>
    <li>Missing <code>Mean Combined Energy (Wh)</code> rows: <strong>{phys["missing_energy_rows"]}</strong></li>
  </ul>

  <h2>3. Missingness by Variable Family (Clean Dataset)</h2>
  {family_missing.to_html(index=False, float_format=lambda x: f"{x:.2f}")}

  <h2>4. Mean Combined Energy (Wh) by Prompt Length</h2>
  {length_stats.to_html(index=False, float_format=lambda x: f"{x:.4f}")}

  <h2>5. Top Correlations with Mean Combined Energy (Wh) (Non-Causal)</h2>
  {corr_table.to_html(index=False, float_format=lambda x: f"{x:.4f}")}

  <h2>6. Visual Distributions</h2>
  <img src="figures/energy_by_length.png" alt="Energy by length">
  <img src="figures/energy_by_company.png" alt="Energy by company">
  <img src="figures/snapshot_coverage.png" alt="Snapshot coverage">
  <img src="figures/energy_correlations.png" alt="Energy correlations">
</body>
</html>
"""
    eda_path = reports_dir / "eda_summary.html"
    eda_path.write_text(html_content, encoding="utf-8")
    return eda_path
