# VERDE — Verified Environmental Routing Decision Engine

**MindShift 3.0 Hackathon Presentation**

---

## Slide 1 — The Problem: One-Size-Fits-All AI Waste

- Users and applications routinely send simple prompts (facts, formatting, basic Q&A) to heavyweight frontier reasoning models.
- Heavy models consume up to **10x–100x more energy** (`Wh`), emit proportionally more carbon (`gCO2e`), and evaporate more datacenter water (`mL`) than lightweight models that already meet task quality.
- **Core Goal:** Route every prompt to the **lowest-energy qualified model** without silently sacrificing quality or latency.

---

## Slide 2 — Challenge Alignment (VERDE Solution)

VERDE directly models the trade-offs between **environmental impact**, **benchmark quality**, and **latency performance**:

- **Energy (`Wh`):** Snapshot-derived combined energy (`Mean Combined Energy (Wh)` with min/max bounds).
- **Carbon (`gCO2e`):** `CIF * Energy` (`exact_from_snapshot_cif`).
- **Water (`mL`):**
  - Site cooling water: `(WUE_Site / PUE) * Energy` (`exact_from_snapshot_wue_site_and_pue`).
  - Off-site electricity generation water: `WUE_Source * Energy` (`exact_from_snapshot_wue_source`).
- **Performance & Quality:** Snapshot TTFT (`First AnswerToken (s)`) and domain-specific benchmark thresholds (`tau` on MMLU-Pro, LiveCodeBench, Math 500, AIME 2025, GPQA Diamond, IFBench).

---

## Slide 3 — Data Foundation (`master_environmental_dataset.csv`)

VERDE ingests, cleans, and audits `data/raw/master_environmental_dataset.csv`:

- **Scale:** `59,926` rows, `108` cleaned columns across `402` daily snapshots (`2025-09-10` to `2026-11-18`).
- **Coverage:** `82` unique models, `62` unique API IDs, `8` model companies, `6` cloud hosts, and `4` input length buckets (`Short`, `Medium`, `Long`, `Extra Long`).
- **Verification:** Physical consistency checks confirm carbon and water equations hold within `7.37e-8` max absolute error across the cleaned table.
- **No Silent Fallback:** Every candidate row carries exact `SnapshotDate` provenance and explicit rejection reasons if filtered out.

---

## Slide 4 — Architecture: ML Profiling + Deterministic Optimization

```text
Prompt
  |-> Calibrated PromptAnalyzer (TF-IDF + Logistic Regression + Temperature Scaling)
  |     Predicts: domain, reasoning_need, expected_output_length_bucket
  |-> Adaptive Quality/Latency Policy
  |     low reasoning   -> quality ratio 0.45, max TTFT 3.0 s
  |     medium          -> quality ratio 0.75, max TTFT 15.0 s
  |     high/uncertain  -> quality ratio 0.85, no TTFT cap
  |-> Snapshot Catalog Filter + Deterministic Optimizer
  |     Minimizes prudent or standard Energy (Wh) subject to tau & constraints
  |-> Live Provider Router (Groq / OpenRouter) + Fallback + Simulation Mode
```

- **Conservative Calibration:** Topic-held-out `GroupKFold` validation (`992` training rows). When confidence falls below calibrated thresholds (`domain: 0.80`, `reasoning_need: 0.68`), VERDE raises the quality floor monotonically and uses conservative fallbacks.

---

## Slide 5 — Full-Stack Prototype (FastAPI + Next.js + Streamlit)

- **Backend (`src/api/`):** FastAPI REST service exposing `/api/health`, `/api/options`, `/api/examples`, and `/api/route` with Pydantic v2 validation and OpenAPI docs (`/docs`).
- **Frontend (`frontend/`):** Next.js 15 + TypeScript + Tailwind interface featuring:
  - Prompt composer with complexity presets and optional constraints.
  - All-models `<select>` dropdown that **automatically switches** to the chosen model on submit (with an explicit **Lock model** toggle for manual pinning).
  - **Environmental & Latency Receipt** comparing selected model deltas vs the highest-quality feasible baseline.
  - **Candidate Ledger** listing `Pareto`, `Feasible`, and `Rejected` classifications for every model.
- **Legacy UI (`app.py`):** Streamlit prototype backed by the same `VerdeService` layer.

---

## Slide 6 — Observed Live Routing Results

Observed via `VerdeService` with `execution_mode="live"` and adaptive automatic routing:

1. **Simple Prompt:** `"What is the capital of France?"`
   - Profile: `reasoning = low`, `tau = 44.32`
   - Auto-selected: **`GPT-4.1 mini`** (`OpenAI via Azure`, executed live on `groq/openai/gpt-oss-20b`, `LIVE_OK`)
   - Savings vs `Claude 4.1 Opus`: **`-1.884 Wh`** energy, **`-0.68 s`** TTFT
2. **Complex Math Proof:** `"Prove by mathematical induction and modular arithmetic that there are infinitely many primes congruent to 3 mod 4."`
   - Profile: `reasoning = medium`, `tau = 73.45`
   - Auto-switched: **`Grok 3 mini Reasoning (high)`** (`xAI via xAI`, executed live on `openrouter/x-ai/grok-4.3`, `LIVE_OK`)
   - Savings vs `o3`: **`-2.250 Wh`** energy

---

## Slide 7 — Reliability, Fallbacks & Testing

- **Live Provider Resilience:** Ordered fallback across `available_feasible` candidates (`Groq` -> `OpenRouter` -> deterministic refusal in strict `live` mode, or `SIMULATED_OK` in `auto` mode).
- **Explicit Refusal:** If zero models satisfy constraints, VERDE refuses selection and returns relaxation guidance (`relaxation_advice`) instead of silently breaking constraints.
- **Automated Test Suite (`pytest`):** **`23` passing tests** covering:
  - Phase 1 data cleaning & physical equation checks
  - Leakage-free Phase 2 causal features & chronological splits
  - Horizon forecasting backtests & uncertainty calibration
  - Prompt profile calibration & domain switching
  - FastAPI endpoints, adaptive switching, manual pinning, fallback, and refusal

---

## Slide 8 — Conclusion & Next Steps

- **Verified:** Built end-to-end on `master_environmental_dataset.csv` with strict provenance, reproducible ML training scripts, clean REST + TypeScript architecture, and live LLM execution.
- **Next Steps:**
  - Integrate real-time regional grid carbon intensity (`CIF`) telemetry.
  - Expand live provider adapters and token-level post-call energy reconciliation.
  - Deploy container images for production API + Next.js hosting.
