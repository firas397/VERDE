"""Exact column metadata, units, families, and ML roles for GreenProof AI."""

from __future__ import annotations

from dataclasses import dataclass

EXCLUDED_COLUMNS: tuple[str, ...] = ("Chatbot Arena",)

IDENTIFICATION_COLS: tuple[str, ...] = (
    "SnapshotDate",
    "Model",
    "API ID",
    "Company",
    "Size",
    "Hardware",
    "Host",
    "length",
    "Query Length",
    "ContextWindow",
)

PERCENTAGE_QUALITY_COLS: tuple[str, ...] = (
    "AA-LCR (Long Context Reasoning)",
    "AA-OmniscienceAccuracy",
    "AA-OmniscienceNon-HallucinationRate",
    "AIME 2024 (Competition Math)",
    "AIME 2025 (Competition Math)",
    "APEX-Agents-AA",
    "CritPt (Physics Reasoning)",
    "GDPval-AA",
    "GPQA Diamond (Scientific Reasoning)",
    "HumanEval (Coding)",
    "Humanity's Last Exam (Reasoning & Knowledge)",
    "IFBench (Instruction Following)",
    "LiveCodeBench (Coding)",
    "MMLU-Pro (Reasoning & Knowledge)",
    "MMMU-Pro (Visual Reasoning)",
    "Math 500 (Competition Math)",
    "SciCode (Coding)",
    "Terminal-Bench Hard (Agentic Coding & Terminal Use)",
    "𝜏²-Bench Telecom (Agentic Tool Use)",
)

SIGNED_SCORE_QUALITY_COLS: tuple[str, ...] = (
    "ArtificialAnalysisOmniscience Index",
)

NUMERIC_QUALITY_COLS: tuple[str, ...] = (
    "Artificial Analysis Intelligence Index",
)

TOKENS_PER_SEC_COLS: tuple[str, ...] = (
    "MedianTokens/s",
    "P25Tokens/s",
    "P5Tokens/s",
    "P75Tokens/s",
    "P95Tokens/s",
)

LATENCY_COLS: tuple[str, ...] = (
    "First AnswerToken (s)",
    "MedianFirst Chunk (s)",
    "P5First Chunk (s)",
    "P25First Chunk (s)",
    "P75First Chunk (s)",
    "P95First Chunk (s)",
)

INFRASTRUCTURE_COLS: tuple[str, ...] = (
    "GPUs Power Draw",
    "Non-GPUs Power Draw",
    "Max GPU Power Utilization",
    "Min GPU Power Utilization",
    "Non-GPU Power Utilization",
    "PUE",
    "WUE (Site)",
    "WUE (Source)",
    "CIF",
)

DUPLICATE_KEY_COLS: tuple[str, ...] = ("SnapshotDate", "Model", "length")


@dataclass(frozen=True)
class ColumnSpec:
    family: str
    unit: str
    target_dtype: str
    definition: str
    source_type: str
    recommended_role: str


_EXACT_SPECS: dict[str, ColumnSpec] = {
    "SnapshotDate": ColumnSpec(
        "Identification", "date (YYYY-MM-DD)", "datetime64[ns]",
        "Benchmark and infrastructure snapshot observation date (raw MM/DD/YYYY).",
        "metadata", "identifier_time",
    ),
    "Model": ColumnSpec(
        "Identification", "category", "string",
        "Display model name (may include reasoning/variant suffix).",
        "metadata", "identifier",
    ),
    "API ID": ColumnSpec(
        "Identification", "string", "string",
        "Provider API model identifier.",
        "metadata", "identifier",
    ),
    "Company": ColumnSpec(
        "Identification", "category", "string",
        "Model creator organization.",
        "metadata", "feature",
    ),
    "Size": ColumnSpec(
        "Identification", "category", "string",
        "Model size tier (Nano, Micro, Small, Medium, Large).",
        "metadata", "feature",
    ),
    "Hardware": ColumnSpec(
        "Identification", "category", "string",
        "Serving accelerator hardware profile.",
        "infra_assumption", "feature",
    ),
    "Host": ColumnSpec(
        "Identification", "category", "string",
        "Cloud/API hosting provider.",
        "metadata", "feature",
    ),
    "length": ColumnSpec(
        "Identification", "category", "string",
        "Prompt length bucket (Short, Medium, Long, Extra Long).",
        "metadata", "feature",
    ),
    "Query Length": ColumnSpec(
        "Identification", "tokens", "int64",
        "Nominal prompt query token count for the length bucket.",
        "metadata", "feature",
    ),
    "ContextWindow": ColumnSpec(
        "Identification", "tokens", "int64",
        "Maximum model context window in tokens (parsed from k/m suffix).",
        "metadata", "feature",
    ),
    "Chatbot Arena": ColumnSpec(
        "Quality", "score", "excluded",
        "Chatbot Arena score; completely empty ('--' or NaN) in raw dataset.",
        "benchmark", "exclude_empty",
    ),
    "Artificial Analysis Intelligence Index": ColumnSpec(
        "Quality", "index_points", "float64",
        "Composite Artificial Analysis intelligence benchmark score.",
        "benchmark", "quality_metric",
    ),
    "ArtificialAnalysisOmniscience Index": ColumnSpec(
        "Quality", "index_points", "float64",
        "Artificial Analysis Omniscience index (signed score; raw uses Unicode minus).",
        "benchmark", "quality_metric",
    ),
    "GPUs Power Draw": ColumnSpec(
        "Infrastructure", "kW", "float64",
        "Estimated GPU cluster power draw assumption.",
        "infra_assumption", "leakage_risk_energy",
    ),
    "Non-GPUs Power Draw": ColumnSpec(
        "Infrastructure", "kW", "float64",
        "Estimated non-GPU system power draw assumption.",
        "infra_assumption", "leakage_risk_energy",
    ),
    "Max GPU Power Utilization": ColumnSpec(
        "Infrastructure", "ratio (0-1)", "float64",
        "Upper-bound GPU power utilization factor.",
        "infra_assumption", "leakage_risk_energy",
    ),
    "Min GPU Power Utilization": ColumnSpec(
        "Infrastructure", "ratio (0-1)", "float64",
        "Lower-bound GPU power utilization factor.",
        "infra_assumption", "leakage_risk_energy",
    ),
    "Non-GPU Power Utilization": ColumnSpec(
        "Infrastructure", "ratio (0-1)", "float64",
        "Non-GPU power utilization factor.",
        "infra_assumption", "leakage_risk_energy",
    ),
    "PUE": ColumnSpec(
        "Infrastructure", "ratio", "float64",
        "Power Usage Effectiveness of hosting datacenter.",
        "infra_assumption", "infra_factor",
    ),
    "WUE (Site)": ColumnSpec(
        "Infrastructure", "L/kWh (mL/Wh)", "float64",
        "On-site Water Usage Effectiveness factor.",
        "infra_assumption", "infra_factor",
    ),
    "WUE (Source)": ColumnSpec(
        "Infrastructure", "L/kWh (mL/Wh)", "float64",
        "Off-site electricity source Water Usage Effectiveness factor.",
        "infra_assumption", "infra_factor",
    ),
    "CIF": ColumnSpec(
        "Infrastructure", "kgCO2e/kWh (gCO2e/Wh)", "float64",
        "Carbon Intensity Factor of grid electricity.",
        "infra_assumption", "infra_factor",
    ),
}


def classify_column(col: str) -> ColumnSpec:
    """Return structured metadata specification for any of the 109 dataset columns."""
    if col in _EXACT_SPECS:
        return _EXACT_SPECS[col]

    if col in PERCENTAGE_QUALITY_COLS:
        return ColumnSpec(
            "Quality", "% (0-100)", "float64",
            f"Quality benchmark score for {col} (parsed from percentage string).",
            "benchmark", "quality_metric",
        )

    if col in LATENCY_COLS:
        return ColumnSpec(
            "Performance", "s", "float64",
            f"Latency metric: {col}.",
            "measured_performance", "target_or_leakage_risk",
        )

    if col in TOKENS_PER_SEC_COLS:
        return ColumnSpec(
            "Performance", "tokens/s", "float64",
            f"Generation throughput metric: {col}.",
            "measured_performance", "leakage_risk_energy",
        )

    if col.startswith(("Mean ", "Std ")) and (
        "Energy (Wh)" in col or "Carbon (gCO2e)" in col or "Water (" in col
    ):
        if "Energy (Wh)" in col:
            unit = "Wh"
            role = "target_candidate" if col == "Mean Combined Energy (Wh)" else "leakage_risk_energy"
            src = "derived_energy"
        elif "Carbon (gCO2e)" in col:
            unit = "gCO2e"
            role = "derived_deterministic"
            src = "derived_deterministic_impact"
        else:
            unit = "mL"
            role = "derived_deterministic"
            src = "derived_deterministic_impact"
        return ColumnSpec(
            "Impact", unit, "float64",
            f"Per-request environmental impact indicator: {col}.",
            src, role,
        )

    if "Prompts (" in col:
        if "(TonsCO2e)" in col:
            unit = "TonsCO2e"
        elif "(MWh)" in col:
            unit = "MWh"
        elif "(kL)" in col or "(Kiloliter)" in col:
            unit = "kL"
        else:
            unit = "unknown"
        return ColumnSpec(
            "Projection", unit, "float64",
            f"Scaled projection / equivalence metric across billions of prompts: {col}.",
            "projection_equivalence", "exclude_projection",
        )

    return ColumnSpec("Unknown", "unknown", "object", col, "unknown", "review")
