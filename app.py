"""VERDE — Prompt-First User Interface (write a prompt, the system does the rest)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.api.schemas import RouteRequest, RouteResponse
from src.api.service import VerdeService
from src.models.impact_calculator import (
    PROVENANCE_CARBON,
    PROVENANCE_WATER_SITE,
    PROVENANCE_WATER_SOURCE,
)

ROOT = Path(__file__).resolve().parent
AUTO_MODEL_LABEL = "Auto (VERDE selects)"

st.set_page_config(
    page_title="VERDE — Sustainable AI Router",
    page_icon="🌿",
    layout="centered",
)


@st.cache_resource
def get_verde_service() -> VerdeService:
    return VerdeService(project_root=ROOT)


def main() -> None:
    st.title("VERDE — Ask Once, Route Green")
    st.caption(
        "Enter your prompt. VERDE builds a calibrated prompt profile, adapts quality and latency "
        "policy to prompt complexity, computes carbon and water, and routes to the greenest qualified model."
    )

    service = get_verde_service()
    options = service.get_options()
    all_models = [m.model for m in options.models]
    model_choices = [AUTO_MODEL_LABEL, *all_models]

    if "pin_model_box" not in st.session_state:
        st.session_state["pin_model_box"] = False
    if "pending_model_box" in st.session_state:
        pending = st.session_state.pop("pending_model_box")
        if pending in model_choices:
            st.session_state["selected_model_box"] = pending
    if "selected_model_box" not in st.session_state or st.session_state["selected_model_box"] not in model_choices:
        st.session_state["selected_model_box"] = AUTO_MODEL_LABEL

    # Model selector & execution mode visible above the prompt bar
    m_col, mode_col, lock_col = st.columns([3, 1.5, 1.3])
    selected_choice = m_col.selectbox(
        "Model (auto-switches on submit unless locked)",
        options=model_choices,
        key="selected_model_box",
    )
    execution_mode = mode_col.selectbox(
        "Execution",
        options=["auto", "live", "simulation"],
        index=0,
    )
    with lock_col:
        st.write("")
        st.write("")
        pin_model = st.checkbox(
            "Lock model",
            key="pin_model_box",
            disabled=(selected_choice == AUTO_MODEL_LABEL),
        )

    # Optional overrides tucked cleanly away so the main UI stays prompt-first
    with st.expander("Optional Preferences (Auto-configured by default)", expanded=False):
        c1, c2 = st.columns(2)
        domain_override = c1.selectbox(
            "Task domain",
            options=["Automatic", *options.domains],
            index=0,
        )
        use_custom_quality = c2.checkbox("Override quality ratio (disable adaptive policy)", value=False)
        min_quality_ratio = c2.slider(
            "Min quality ratio (tau)",
            0.35,
            1.00,
            0.80,
            0.02,
            disabled=not use_custom_quality,
        )

        c3, c4 = st.columns(2)
        max_latency_opt = c3.number_input("Max TTFT latency (s, 0 = auto)", min_value=0.0, value=0.0, step=1.0)
        reasoning_override = c4.selectbox(
            "Reasoning need",
            ["Automatic", *options.reasoning_levels],
            index=0,
        )

        c5, c6 = st.columns(2)
        risk_tolerance = c5.radio("Risk tolerance", ["prudent", "standard"], horizontal=True)
        allowed_companies = list(c6.multiselect("Allowed companies (empty = all)", options.companies))

        allowed_hosts = list(st.multiselect("Allowed hosts (empty = all)", options.hosts))
        output_length_override = st.selectbox(
            "Expected output length",
            ["Automatic", *options.output_length_buckets],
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
        submitted = st.form_submit_button("Route & Answer", use_container_width=True, type="primary")

    initial_run = "last_result" not in st.session_state
    if submitted or initial_run:
        st.session_state["last_prompt"] = prompt_text
        if not prompt_text.strip():
            st.session_state.pop("last_result", None)
            st.info("Enter a prompt above and click **Route & Answer**.")
            return

        manual_pinned = (
            selected_choice
            if pin_model and selected_choice != AUTO_MODEL_LABEL
            else None
        )
        req = RouteRequest(
            prompt=prompt_text,
            domain=None if domain_override == "Automatic" else domain_override,  # type: ignore[arg-type]
            reasoning_level=None if reasoning_override == "Automatic" else reasoning_override,  # type: ignore[arg-type]
            expected_output_length_bucket=(
                None if output_length_override == "Automatic" else output_length_override  # type: ignore[arg-type]
            ),
            selected_model=manual_pinned,
            min_quality_ratio=min_quality_ratio if use_custom_quality else None,
            max_latency_s=max_latency_opt if max_latency_opt > 0 else None,
            allowed_companies=allowed_companies,
            allowed_hosts=allowed_hosts,
            risk_tolerance=risk_tolerance,  # type: ignore[arg-type]
            unavailable_models=unavailable_models,
            execution_mode=execution_mode,  # type: ignore[arg-type]
        )
        result = service.route(req)
        st.session_state["last_result"] = result

        routed_model = result.router.used_model or result.recommended_model or AUTO_MODEL_LABEL
        if result.routing_mode == "auto" and routed_model != selected_choice:
            st.session_state["pending_model_box"] = routed_model
            st.rerun()

    result: RouteResponse | None = st.session_state.get("last_result")
    if result is None:
        st.info("Enter a prompt above and click **Route & Answer**.")
        return

    profile = result.profile
    st.divider()
    p_col1, p_col2, p_col3 = st.columns(3)
    domain_source = "manual override" if "domain" in profile.manual_fields else "analyzer"
    p_col1.metric("Task Profile", profile.effective_domain.title(), domain_source)
    p_col2.metric("Prompt Length", profile.length_bucket, f"~{profile.query_length_tokens} input tokens")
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
            f"{profile.effective_quality_ratio:.2f} (tau {result.quality_threshold_tau:.2f}). "
            "Manual settings override uncertain fields."
        )
    elif profile.uncertain_fields:
        st.warning(
            "Expected output length is uncertain. It does not change the prompt-length "
            "catalog bucket or model constraints; set it manually to override."
        )
    else:
        st.caption(
            f"Mode: {result.routing_mode} · Reasoning need: {profile.effective_reasoning_need} · "
            f"risk mode: {result.risk_tolerance} · "
            f"quality ratio: {profile.effective_quality_ratio:.2f} (tau {result.quality_threshold_tau:.2f})"
        )
    confidence_summary = " · ".join(
        f"{name.replace('_', ' ').title()}: {confidence:.0%}"
        for name, confidence in profile.head_confidence.items()
    )
    st.caption(f"Calibrated analyzer confidence — {confidence_summary}")

    if result.status == "RECOMMENDED" and result.router.used_model is not None:
        label = "Pinned Model" if result.routing_mode == "manual" else "Selected Model"
        st.success(
            f"**{label}:** `{result.router.used_model}` (`{result.router.used_api_id}`) "
            f"· {result.recommended_company} via {result.recommended_host} [{result.router.status}]"
        )
        if result.router.fallback_triggered and result.router.fallback_reason:
            st.warning(result.router.fallback_reason)

        st.markdown("### Response")
        st.code(result.router.response_text, language="text")

        winner = next(
            (
                c
                for c in result.candidates
                if c.model == result.router.used_model and c.api_id == result.router.used_api_id
            ),
            None,
        )
        if winner is None:
            st.error("The routed model does not match a scored candidate; refusing an invalid receipt.")
            return
        b0 = result.baseline_comparison

        baseline_label = f" (vs feasible high-quality baseline `{b0.baseline_model}`)" if b0 else ""
        st.markdown(f"### GreenProof Receipt{baseline_label}")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            "Energy (Wh) [snapshot]",
            f"{winner.energy_wh:.3f}",
            f"{b0.energy_delta_wh:+.3f}" if b0 else None,
            delta_color="inverse",
        )
        m2.metric(
            "Carbon (gCO2e) [Calc]",
            f"{winner.carbon_gco2e:.3f}",
            f"{b0.carbon_delta_gco2e:+.3f}" if b0 else None,
            delta_color="inverse",
        )
        m3.metric(
            "Water Site (mL) [Calc]",
            f"{winner.water_site_ml:.3f}",
            f"{b0.water_site_delta_ml:+.3f}" if b0 else None,
            delta_color="inverse",
        )
        m4.metric(
            "Water Source (mL) [Calc]",
            f"{winner.water_source_ml:.3f}",
            f"{b0.water_source_delta_ml:+.3f}" if b0 else None,
            delta_color="inverse",
        )
        m5.metric(
            "TTFT (s) [snapshot]",
            f"{winner.latency_s:.2f}",
            f"{b0.latency_delta_s:+.2f}s" if b0 else None,
            delta_color="inverse",
        )
        st.caption(f"Energy estimate and TTFT value are from snapshot {winner.snapshot_date}.")
    else:
        st.error(f"**{result.status}** — {result.explanation}")
        for line in result.relaxation_advice:
            st.write(f"- {line}")

    with st.expander("Why this model? (Candidates, Pareto Frontier & Provenance)", expanded=False):
        st.write(result.explanation)
        st.markdown(
            f"- **Quality:** `measured_benchmark` (`{result.primary_benchmark}` >= `{result.quality_threshold_tau:.2f}`)\n"
            "- **Energy:** snapshot-derived estimate from reported infrastructure inputs; not directly metered per API call\n"
            "- **TTFT:** measured at the model's source snapshot; no horizon forecast is used for selection\n"
            f"- **Carbon:** `{PROVENANCE_CARBON}` | **Water Site:** `{PROVENANCE_WATER_SITE}` | **Water Source:** `{PROVENANCE_WATER_SOURCE}`"
        )
        if result.candidates:
            cand_df = pd.DataFrame([c.model_dump() for c in result.candidates])
            cols = [
                "model",
                "company",
                "host",
                "feasible",
                "pareto_optimal",
                "quality_score",
                "energy_wh",
                "energy_high_wh",
                "latency_s",
                "carbon_gco2e",
                "water_site_ml",
                "water_source_ml",
                "rejection_reasons",
            ]
            st.dataframe(cand_df[cols], use_container_width=True, height=300)

            plot_df = cand_df.dropna(subset=["quality_score"])
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            rej = plot_df[~plot_df["feasible"]]
            feas = plot_df[plot_df["feasible"] & ~plot_df["pareto_optimal"]]
            par = plot_df[plot_df["pareto_optimal"]]
            if not rej.empty:
                ax.scatter(rej["energy_wh"], rej["quality_score"], alpha=0.35, label="Rejected", color="#9ca3af")
            if not feas.empty:
                ax.scatter(feas["energy_wh"], feas["quality_score"], alpha=0.8, label="Feasible", color="#3b82f6")
            if not par.empty:
                ax.scatter(par["energy_wh"], par["quality_score"], s=85, label="Pareto-optimal", color="#16a34a", edgecolors="black")
            ax.axhline(result.quality_threshold_tau, linestyle="--", color="#dc2626", linewidth=1, label=f"tau={result.quality_threshold_tau:.1f}")
            ax.set_xlabel("Predicted Energy (Wh)")
            ax.set_ylabel(result.primary_benchmark or "Quality")
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
