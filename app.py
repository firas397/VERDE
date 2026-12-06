"""VERDE — Prompt-First User Interface (write a prompt, the system does the rest)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.decision.catalog import infer_length_bucket
from src.decision.constraints import UserPreferences
from src.decision.optimizer import score_and_select
from src.decision.profile import (
    apply_manual_overrides,
    effective_quality_ratio,
    effective_selection_values,
)
from src.models.impact_calculator import (
    PROVENANCE_CARBON,
    PROVENANCE_WATER_SITE,
    PROVENANCE_WATER_SOURCE,
)
from src.models.prompt_analyzer import analyze_prompt, load_prompt_analyzer
from src.router.simulator import simulate_route_and_generate

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="VERDE — Sustainable AI Router",
    page_icon="🌿",
    layout="centered",
)


@st.cache_resource
def load_prompt_analyzer_bundle():
    return load_prompt_analyzer(ROOT / "artifacts" / "prompt_analyzer.joblib")


@st.cache_data
def load_filter_options():
    df = pd.read_parquet(ROOT / "data" / "processed" / "features_energy.parquet", columns=["Company", "Host"])
    return sorted(df["Company"].unique().tolist()), sorted(df["Host"].unique().tolist())


def main() -> None:
    st.title("🌿 VERDE — Ask Once, Route Green")
    st.caption(
        "Enter your prompt. VERDE builds a calibrated prompt profile, uses energy and latency "
        "values from the latest available snapshot, calculates carbon and water, and selects "
        "the greenest qualified model."
    )

    all_companies, all_hosts = load_filter_options()

    # Optional overrides tucked cleanly away so the main UI stays prompt-first
    with st.expander("⚙️ Optional Preferences (Auto-configured by default)", expanded=False):
        c1, c2 = st.columns(2)
        domain_override = c1.selectbox(
            "Task domain",
            options=["Automatic", "general", "coding", "math", "science", "writing", "summarization", "reasoning"],
            index=0,
        )
        min_quality_ratio = c2.slider("Min quality ratio (tau)", 0.50, 1.00, 0.80, 0.02)

        c3, c4 = st.columns(2)
        max_latency_opt = c3.number_input("Max TTFT latency (s, 0 = auto)", min_value=0.0, value=0.0, step=1.0)
        reasoning_override = c4.selectbox(
            "Reasoning need",
            ["Automatic", "any", "low", "medium", "high"],
            index=0,
        )

        c5, c6 = st.columns(2)
        risk_tolerance = c5.radio("Risk tolerance", ["prudent", "standard"], horizontal=True)
        allowed_companies = tuple(c6.multiselect("Allowed companies (empty = all)", all_companies))

        allowed_hosts = tuple(st.multiselect("Allowed hosts (empty = all)", all_hosts))
        output_length_override = st.selectbox(
            "Expected output length",
            ["Automatic", "short", "medium", "long"],
            index=0,
        )
        unavailable_input = st.text_input(
            "Simulate unavailable models (comma-separated)",
            value="",
            placeholder="e.g. Grok 3 mini Reasoning (high)",
        )
        unavailable_models = [m.strip() for m in unavailable_input.split(",") if m.strip()]

    # Primary Prompt Input Form
    with st.form("verde_prompt_form", clear_on_submit=False):
        prompt_text = st.text_area(
            "Your prompt",
            value=st.session_state.get(
                "last_prompt",
                "Write a Python function to clean and validate a CSV dataset with unit tests.",
            ),
            height=115,
            placeholder="Type any prompt...",
        )
        submitted = st.form_submit_button("🌿 Route & Answer", use_container_width=True, type="primary")

    if submitted or "last_prompt" not in st.session_state:
        st.session_state["last_prompt"] = prompt_text

    active_prompt = st.session_state.get("last_prompt", prompt_text)
    if not active_prompt.strip():
        st.info("Enter a prompt above and click **Route & Answer**.")
        return

    prompt_length_bucket, query_len = infer_length_bucket(active_prompt)
    analyzer_bundle = load_prompt_analyzer_bundle()
    analyzed_profile = analyze_prompt(
        active_prompt,
        prompt_length_bucket=prompt_length_bucket,
        bundle=analyzer_bundle,
    )
    profile = apply_manual_overrides(
        analyzed_profile,
        domain=None if domain_override == "Automatic" else domain_override,
        reasoning_need=None if reasoning_override == "Automatic" else reasoning_override,
        expected_output_length_bucket=(
            None if output_length_override == "Automatic" else output_length_override
        ),
    )
    effective_domain, effective_reasoning = effective_selection_values(profile)
    effective_ratio = effective_quality_ratio(min_quality_ratio, profile)

    prefs = UserPreferences(
        domain=effective_domain,
        min_quality_ratio=effective_ratio,
        max_latency_s=max_latency_opt if max_latency_opt > 0 else None,
        reasoning_level=effective_reasoning,
        allowed_companies=allowed_companies,
        allowed_hosts=allowed_hosts,
        risk_tolerance=risk_tolerance,
    )

    decision = score_and_select(
        prompt_text=active_prompt,
        prefs=prefs,
        profile=profile,
        project_root=ROOT,
    )

    router_res = simulate_route_and_generate(
        prompt=active_prompt,
        decision=decision,
        prefs=prefs,
        unavailable_models=unavailable_models,
    )

    # --- Clean Result View ---
    st.divider()
    p_col1, p_col2, p_col3 = st.columns(3)
    domain_source = "manual override" if "domain" in profile.manual_fields else "analyzer"
    p_col1.metric("Task Profile", effective_domain.title(), domain_source)
    p_col2.metric("Prompt Length", profile.length_bucket, f"~{query_len} input tokens")
    p_col3.metric(
        "Expected Output",
        profile.expected_output_length_bucket.title(),
        "manual override" if "expected_output_length_bucket" in profile.manual_fields else "analyzer",
    )

    uncertain_selection = [
        field for field in profile.uncertain_fields if field in {"domain", "reasoning_need"}
    ]
    if uncertain_selection:
        uncertain_list = ", ".join(uncertain_selection)
        st.warning(
            f"Analyzer confidence is insufficient for: {uncertain_list}. "
            f"Using the documented conservative profile; quality ratio increased to "
            f"{effective_ratio:.2f} (tau {decision.quality_threshold_tau:.2f}). "
            "Manual settings override uncertain fields."
        )
    elif profile.uncertain_fields:
        st.warning(
            "Expected output length is uncertain. It does not change the prompt-length "
            "catalog bucket or model constraints; set it manually to override."
        )
    else:
        st.caption(
            f"Reasoning need: {effective_reasoning} · risk mode: {risk_tolerance} · "
            f"quality ratio: {effective_ratio:.2f} (tau {decision.quality_threshold_tau:.2f})"
        )
    confidence_summary = " · ".join(
        f"{name.replace('_', ' ').title()}: {confidence:.0%}"
        for name, confidence in profile.head_confidence.items()
    )
    st.caption(f"Calibrated analyzer confidence — {confidence_summary}")

    if decision.status == "RECOMMENDED" and router_res.used_model is not None:
        st.success(
            f"**Selected Model:** `{router_res.used_model}` (`{router_res.used_api_id}`) "
            f"· {decision.recommended_company} via {decision.recommended_host}"
        )
        if router_res.fallback_triggered:
            st.warning(router_res.fallback_reason)

        st.markdown("### Response")
        st.code(router_res.response_text, language="text")

        cands = decision.candidates
        winner_matches = cands[
            (cands["Model"] == router_res.used_model)
            & (cands["API ID"].astype(str) == str(router_res.used_api_id))
        ]
        if winner_matches.empty:
            st.error("The routed model does not match a scored candidate; refusing an invalid receipt.")
            return
        winner_row = winner_matches.iloc[0]
        valid_q = cands[cands["feasible"]].dropna(subset=["quality_score"])
        b0_row = valid_q.sort_values(["quality_score", "pred_energy_wh"], ascending=[False, True]).iloc[0]

        st.markdown(f"### GreenProof Receipt (vs feasible high-quality baseline `{b0_row['Model']}`)")
        m1, m2, m3, m4, m5 = st.columns(5)
        snapshot_date = pd.to_datetime(winner_row["SnapshotDate"]).date()
        m1.metric("Energy (Wh) [snapshot estimate]", f"{winner_row['pred_energy_wh']:.3f}", f"{winner_row['pred_energy_wh'] - b0_row['pred_energy_wh']:+.3f}", delta_color="inverse")
        m2.metric("Carbon (gCO2e) [Calc]", f"{winner_row['pred_carbon_gco2e']:.3f}", f"{winner_row['pred_carbon_gco2e'] - b0_row['pred_carbon_gco2e']:+.3f}", delta_color="inverse")
        m3.metric("Water Site (mL) [Calc]", f"{winner_row['pred_water_site_ml']:.3f}", f"{winner_row['pred_water_site_ml'] - b0_row['pred_water_site_ml']:+.3f}", delta_color="inverse")
        m4.metric("Water Source (mL) [Calc]", f"{winner_row['pred_water_source_ml']:.3f}", f"{winner_row['pred_water_source_ml'] - b0_row['pred_water_source_ml']:+.3f}", delta_color="inverse")
        m5.metric("TTFT (s) [snapshot]", f"{winner_row['pred_latency_s']:.2f}", f"{winner_row['pred_latency_s'] - b0_row['pred_latency_s']:+.2f}s", delta_color="inverse")
        st.caption(f"Energy estimate and TTFT value are from snapshot {snapshot_date}.")
    else:
        st.error(f"**{decision.status}** — {decision.explanation}")
        for line in decision.relaxation_advice:
            st.write(f"- {line}")

    with st.expander("🔍 Why this model? (Candidates, Pareto Frontier & Provenance)", expanded=False):
        st.write(decision.explanation)
        st.markdown(
            f"- **Quality:** `measured_benchmark` (`{decision.primary_benchmark}` >= `{decision.quality_threshold_tau:.2f}`)\n"
            "- **Energy:** snapshot-derived estimate from reported infrastructure inputs; not directly metered per API call\n"
            "- **TTFT:** measured at the model's source snapshot; no horizon forecast is used for selection\n"
            f"- **Carbon:** `{PROVENANCE_CARBON}` | **Water Site:** `{PROVENANCE_WATER_SITE}` | **Water Source:** `{PROVENANCE_WATER_SOURCE}`"
        )
        if not decision.candidates.empty:
            cols = [
                "Model", "Company", "Host", "feasible", "pareto_optimal",
                "quality_score", "pred_energy_wh", "pred_energy_high_wh",
                "pred_latency_s", "pred_carbon_gco2e", "pred_water_site_ml",
                "pred_water_source_ml", "rejection_reasons",
            ]
            st.dataframe(decision.candidates[cols], use_container_width=True, height=300)

            plot_df = decision.candidates.dropna(subset=["quality_score"])
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            rej = plot_df[~plot_df["feasible"]]
            feas = plot_df[plot_df["feasible"] & ~plot_df["pareto_optimal"]]
            par = plot_df[plot_df["pareto_optimal"]]
            if not rej.empty:
                ax.scatter(rej["pred_energy_wh"], rej["quality_score"], alpha=0.35, label="Rejected", color="#9ca3af")
            if not feas.empty:
                ax.scatter(feas["pred_energy_wh"], feas["quality_score"], alpha=0.8, label="Feasible", color="#3b82f6")
            if not par.empty:
                ax.scatter(par["pred_energy_wh"], par["quality_score"], s=85, label="Pareto-optimal", color="#16a34a", edgecolors="black")
            ax.axhline(decision.quality_threshold_tau, linestyle="--", color="#dc2626", linewidth=1, label=f"tau={decision.quality_threshold_tau:.1f}")
            ax.set_xlabel("Predicted Energy (Wh)")
            ax.set_ylabel(decision.primary_benchmark or "Quality")
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
