"""VERDE — Prompt-First User Interface (write a prompt, the system does the rest)."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.decision.catalog import infer_length_bucket
from src.decision.constraints import UserPreferences
from src.decision.optimizer import score_and_select
from src.models.impact_calculator import (
    PROVENANCE_CARBON,
    PROVENANCE_WATER_SITE,
    PROVENANCE_WATER_SOURCE,
)
from src.router.simulator import simulate_route_and_generate

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="VERDE — Sustainable AI Router",
    page_icon="🌿",
    layout="centered",
)


@st.cache_resource
def load_artifacts():
    energy_art = joblib.load(ROOT / "artifacts" / "energy_model.joblib")
    latency_art = joblib.load(ROOT / "artifacts" / "latency_model.joblib")
    return energy_art, latency_art


@st.cache_data
def load_filter_options():
    df = pd.read_parquet(ROOT / "data" / "processed" / "features_energy.parquet", columns=["Company", "Host"])
    return sorted(df["Company"].unique().tolist()), sorted(df["Host"].unique().tolist())


def main() -> None:
    st.title("🌿 VERDE — Ask Once, Route Green")
    st.caption(
        "Enter your prompt. VERDE predicts energy & latency with 90% conformal bounds, "
        "calculates carbon & water (Site/Source), and selects the greenest qualified LLM."
    )

    energy_art, latency_art = load_artifacts()
    all_companies, all_hosts = load_filter_options()

    # Optional overrides tucked cleanly away so the main UI stays prompt-first
    with st.expander("⚙️ Optional Preferences (Auto-configured by default)", expanded=False):
        c1, c2 = st.columns(2)
        domain = c1.selectbox(
            "Task domain (manual profile)",
            options=["general", "coding", "math", "science", "writing", "summarization", "reasoning"],
            index=0,
        )
        min_quality_ratio = c2.slider("Min quality ratio (tau)", 0.50, 1.00, 0.80, 0.02)

        c3, c4 = st.columns(2)
        max_latency_opt = c3.number_input("Max TTFT latency (s, 0 = auto)", min_value=0.0, value=0.0, step=1.0)
        reasoning_level = c4.selectbox("Reasoning level", ["any", "low", "medium", "high"], index=0)

        c5, c6 = st.columns(2)
        risk_tolerance = c5.radio("Risk tolerance", ["prudent", "standard"], horizontal=True)
        allowed_companies = tuple(c6.multiselect("Allowed companies (empty = all)", all_companies))

        allowed_hosts = tuple(st.multiselect("Allowed hosts (empty = all)", all_hosts))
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

    length_bucket, query_len = infer_length_bucket(active_prompt)

    prefs = UserPreferences(
        domain=domain,
        min_quality_ratio=min_quality_ratio,
        max_latency_s=max_latency_opt if max_latency_opt > 0 else None,
        reasoning_level=reasoning_level,
        allowed_companies=allowed_companies,
        allowed_hosts=allowed_hosts,
        risk_tolerance=risk_tolerance,
    )

    decision = score_and_select(
        prompt_text=active_prompt,
        prefs=prefs,
        project_root=ROOT,
        energy_artifact=energy_art,
        latency_artifact=latency_art,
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
    p_col1.metric("Task Profile", domain.title(), "manual / default")
    p_col2.metric("Prompt Length", length_bucket, f"~{query_len} tok")
    p_col3.metric("Risk Mode", risk_tolerance.title())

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
        winner_row = cands[cands["Model"] == router_res.used_model].iloc[0]
        valid_q = cands.dropna(subset=["quality_score"])
        b0_row = valid_q.sort_values(["quality_score", "pred_energy_wh"], ascending=[False, True]).iloc[0]

        st.markdown(f"### GreenProof Receipt (vs High-Quality Baseline `{b0_row['Model']}`)")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Energy (Wh) [ML]", f"{winner_row['pred_energy_wh']:.3f}", f"{winner_row['pred_energy_wh'] - b0_row['pred_energy_wh']:+.3f}", delta_color="inverse")
        m2.metric("Carbon (gCO2e) [Calc]", f"{winner_row['pred_carbon_gco2e']:.3f}", f"{winner_row['pred_carbon_gco2e'] - b0_row['pred_carbon_gco2e']:+.3f}", delta_color="inverse")
        m3.metric("Water Site (mL) [Calc]", f"{winner_row['pred_water_site_ml']:.3f}", f"{winner_row['pred_water_site_ml'] - b0_row['pred_water_site_ml']:+.3f}", delta_color="inverse")
        m4.metric("Water Source (mL) [Calc]", f"{winner_row['pred_water_source_ml']:.3f}", f"{winner_row['pred_water_source_ml'] - b0_row['pred_water_source_ml']:+.3f}", delta_color="inverse")
        m5.metric("TTFT (s) [ML]", f"{winner_row['pred_latency_s']:.2f}", f"{winner_row['pred_latency_s'] - b0_row['pred_latency_s']:+.2f}s", delta_color="inverse")
    else:
        st.error(f"**{decision.status}** — {decision.explanation}")
        for line in decision.relaxation_advice:
            st.write(f"- {line}")

    with st.expander("🔍 Why this model? (Candidates, Pareto Frontier & Provenance)", expanded=False):
        st.write(decision.explanation)
        st.markdown(
            f"- **Quality:** `measured_benchmark` (`{decision.primary_benchmark}` >= `{decision.quality_threshold_tau:.2f}`)\n"
            "- **Energy & TTFT:** `predicted_ml_conformal` (90% split-conformal bounds)\n"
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
