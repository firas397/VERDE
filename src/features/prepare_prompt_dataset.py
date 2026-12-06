"""Prepare prompt-analysis targets without retaining answer text in the feature table."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.features.domain_mapping import map_domain


def visible_answer_text(full_answer: object) -> str:
    """Remove model-internal think blocks before measuring user-visible output."""
    if not isinstance(full_answer, str):
        return ""
    text = full_answer
    if "</think>" in text:
        text = text.rsplit("</think>", maxsplit=1)[1]
    else:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    return text.strip()


def output_length_bucket(full_answer: object) -> str:
    """Bucket visible answer length by whitespace words as a tokenizer-free proxy."""
    answer = visible_answer_text(full_answer)
    if not answer:
        return "uncertain"
    word_count = len(answer.split())
    if word_count <= 256:
        return "short"
    if word_count <= 768:
        return "medium"
    return "long"


def prepare_prompt_dataset(
    raw_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    root = Path(__file__).resolve().parents[2]
    source = raw_path or root / "data" / "raw" / "prompts_real.csv"
    destination = output_path or root / "data" / "processed" / "prompts_final.csv"
    df = pd.read_csv(source, low_memory=False)

    if not {"prompt", "full_answer", "primary_domain", "complexity_score", "requires_reasoning"}.issubset(df.columns):
        raise ValueError("Prompt data is missing columns required to build analyzer targets.")

    df["domain"] = df["primary_domain"].apply(map_domain)
    df["reasoning_need"] = df.apply(
        lambda row: (
            ("low" if row["complexity_score"] <= 2 else "medium")
            if not bool(row["requires_reasoning"])
            else ("high" if row["complexity_score"] >= 4 else "medium")
        ),
        axis=1,
    )
    df["expected_output_length_bucket"] = df["full_answer"].apply(output_length_bucket)
    df["prompt_group"] = (
        df["primary_domain"].fillna("unknown").astype(str).str.strip().str.casefold()
    )

    prepared = df[
        ["prompt", "domain", "reasoning_need", "expected_output_length_bucket", "prompt_group"]
    ].copy()
    if prepared["prompt"].isna().any() or prepared["prompt_group"].eq("").any():
        raise ValueError("Prompt text and group identifiers must be present.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(destination, index=False)
    return prepared


if __name__ == "__main__":
    result = prepare_prompt_dataset()
    print("Domain:\n", result["domain"].value_counts())
    print("\nReasoning need:\n", result["reasoning_need"].value_counts())
    print("\nOutput length:\n", result["expected_output_length_bucket"].value_counts())
    print("\nSaved:", result.shape)