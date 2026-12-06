"""Reproducible Phase 1 entrypoint: audit, clean, export parquet, and generate EDA."""

from __future__ import annotations

from pathlib import Path

from src.data.audit import build_data_dictionary, write_audit_reports
from src.data.clean import clean_dataset, load_raw_dataset
from src.data.eda import generate_eda_outputs


def run_phase1(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[2]
    raw_path = root / "data" / "raw" / "master_environmental_dataset.csv"
    interim_dir = root / "data" / "interim"
    processed_dir = root / "data" / "processed"
    reports_dir = root / "reports"

    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset(raw_path)
    clean_df, corrections = clean_dataset(raw_df)

    clean_parquet_path = processed_dir / "environmental_clean.parquet"
    clean_df.to_parquet(clean_parquet_path, index=False)

    quality_checks = write_audit_reports(raw_df, clean_df, corrections, reports_dir)
    data_dict_df = build_data_dictionary(raw_df, clean_df)
    generate_eda_outputs(clean_df, data_dict_df, quality_checks, reports_dir)

    print(f"Raw shape:   {raw_df.shape}")
    print(f"Clean shape: {clean_df.shape}")
    print(f"Saved:       {clean_parquet_path}")
    print(f"Reports in:  {reports_dir}")
    return clean_parquet_path


if __name__ == "__main__":
    run_phase1()
