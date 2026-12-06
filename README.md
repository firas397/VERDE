# VERDE — Verified Environmental Routing Decision Engine

**VERDE** is a reproducible, ML-assisted sustainable LLM router built for the **MindShift 3.0** challenge. For every prompt, VERDE predicts task complexity, filters candidate models from dated snapshots of `data/raw/master_environmental_dataset.csv` against quality and latency thresholds, selects the lowest-energy qualified model with deterministic carbon and water accounting, and routes the request live via **Groq** / **OpenRouter** (with automatic fallback and simulation support).

---

## Challenge Fit & Eliminator Checklist

| Criterion | Status in VERDE | Location |
| :--- | :--- | :--- |
| **GitHub Repository** | Public source repository | [github.com/firas397/VERDE](https://github.com/firas397/VERDE) |
| **README & Setup** | Full architecture, setup & reproduction steps | [README.md](./README.md) |
| **Dependencies & License** | Python + Node dependencies, MIT License | [requirements.txt](./requirements.txt), [frontend/package.json](./frontend/package.json), [LICENSE](./LICENSE) |
| **Working Prototype** | FastAPI REST API + Next.js UI + Streamlit UI | [src/api/main.py](./src/api/main.py), [frontend/](./frontend/), [app.py](./app.py) |
| **Demo** | End-to-end automated CLI demo & recording guide | [scripts/demo_e2e.py](./scripts/demo_e2e.py), [docs/DEMO.md](./docs/DEMO.md) |
| **Presentation Materials** | Markdown & standalone HTML slide deck | [docs/VERDE_Presentation.md](./docs/VERDE_Presentation.md), [docs/VERDE_Slides.html](./docs/VERDE_Slides.html) |
| **Fits the Challenge** | Optimizes Energy (Wh), Carbon (gCO2e), Water (Site/Source mL), Latency (TTFT), and Quality (`tau`) | [src/decision/optimizer.py](./src/decision/optimizer.py), [src/models/impact_calculator.py](./src/models/impact_calculator.py) |
| **Uses Required Dataset** | Ingests, cleans, audits, and routes over `master_environmental_dataset.csv` | [data/raw/master_environmental_dataset.csv](./data/raw/master_environmental_dataset.csv), [src/data/run_phase1.py](./src/data/run_phase1.py) |

---

## How the System Works

```text
User prompt (+ optional Model selector / Constraints)
  -> Calibrated PromptAnalyzer (domain, reasoning_need, expected_output_length_bucket)
  -> Input length bucket mapping (Short / Medium / Long / Extra Long)
  -> Adaptive quality floor & latency policy (or manual constraints)
  -> Snapshot catalog from master_environmental_dataset.csv
  -> Hard feasibility filtering + deterministic Carbon & Site/Source Water calculation
  -> Lowest-energy feasible candidate selection (auto-switches UI model selector)
  -> Live execution (Groq / OpenRouter) with automatic fallback or simulation receipt
```

### Key Design Principles

1. **Dataset-Grounded (`master_environmental_dataset.csv`):** Phase 1 cleans `59,926` rows across `82` unique models, `8` companies, `6` hosts, and `402` daily snapshots (`2025-09-10` to `2026-11-18`) with physics verification errors below `1e-7`.
2. **Adaptive Automatic Routing:** When no explicit quality/latency floor is forced, `VerdeService.route()` adapts thresholds from the prompt's calibrated reasoning need (`low` -> quality ratio `0.45`, TTFT cap `3.0 s`; `medium` -> `0.75`, `15.0 s`; `high` -> `0.85`). Simple prompts automatically switch from heavy models down to fast, low-energy models, while complex reasoning prompts route to stronger reasoning models.
3. **Manual Pinning Option:** Users can browse all catalog models in the UI dropdown and either let VERDE auto-switch on submit (default) or check **Lock model** to force a specific candidate.
4. **Honest Provenance:** Candidate energy is clearly marked as a snapshot-derived estimate (`Mean Combined Energy (Wh)`), TTFT as `measured_at_snapshot`, quality as `measured_benchmark`, and carbon/water are derived deterministically from catalog `CIF`, `WUE (Site)`, `WUE (Source)`, and `PUE`.
5. **Conservative Uncertainty Handling:** When calibrated PromptAnalyzer confidence falls below its threshold, VERDE falls back conservatively (`general` domain / `high` reasoning) and raises the quality floor monotonically.

---

## Requirements & Setup

### 1. Python Environment (Backend + ML Pipeline + Legacy UI)

Python 3.10+ is recommended. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Configure optional live LLM routing keys (never commit `.env`):

```powershell
copy .env.example .env
# Edit .env and add GROQ_API_KEY and/or OPENROUTER_API_KEY
```

### 2. Required Datasets

The repository expects these source files under `data/raw/`:

- `data/raw/master_environmental_dataset.csv` (environmental, energy, latency, infrastructure, and benchmark snapshots)
- `data/raw/router_dataset_openai_gpt-oss-120b.jsonl` (prompt-labeling source for the calibrated PromptAnalyzer)

See [DATA_USAGE.md](./DATA_USAGE.md) for dataset provenance and upstream licensing notes.

---

## Reproduce the Data & ML Pipeline

Run from the repository root in order:

```powershell
python -m src.data.run_phase1
python -m src.features.run_phase2
python -m src.features.prepare_prompt_dataset
python -m src.models.train_prompt_analyzer
python -m src.models.train_energy
python -m src.models.train_latency
```

Artifacts are written to `data/processed/`, `reports/`, and `artifacts/` (`artifacts/*.joblib` is gitignored so retrain `train_prompt_analyzer` after a fresh clone).

---

## Run the Application

### Option A — FastAPI Backend + Next.js Frontend (Recommended)

1. **Start the FastAPI REST API** (from the repository root):
   ```powershell
   .\.venv\Scripts\uvicorn.exe src.api.main:app --reload --port 8000
   ```
   OpenAPI docs are available at `http://localhost:8000/docs`.

2. **Start the Next.js TypeScript Frontend** (requires Node.js 20+):
   ```powershell
   cd frontend
   copy .env.local.example .env.local
   npm install
   npm run dev
   ```
   Open `http://localhost:3000`.

### Option B — Streamlit Prototype

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Option C — End-to-End CLI Demo

```powershell
.\.venv\Scripts\python.exe scripts\demo_e2e.py
```

---

## Tests

Run the full automated verification suite (`23` tests covering Phase 1 cleaning, leakage-free feature engineering, forecasting backtests, impact physics, prompt profile calibration, router fallback/refusal, and FastAPI REST endpoints):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Presentation & Demo Materials

- **Slide Deck (Markdown):** [docs/VERDE_Presentation.md](./docs/VERDE_Presentation.md)
- **Standalone Browser / Printable PDF Slides:** [docs/VERDE_Slides.html](./docs/VERDE_Slides.html)
- **Demo Guide & Recording Checklist:** [docs/DEMO.md](./docs/DEMO.md)

---

## Repository Map

```text
app.py                         # Streamlit UI delegating to VerdeService
scripts/demo_e2e.py            # Reproducible CLI demo showcasing low vs high routing
docs/                          # Presentation slides and demo walkthrough
src/
  api/                         # FastAPI REST API (main.py, schemas.py, service.py)
  data/                        # Phase 1 cleaning & auditing of master_environmental_dataset.csv
  features/                    # Phase 2 causal features, temporal splits & prompt labels
  models/                      # PromptAnalyzer, impact calculator, offline forecast trainers
  evaluation/                  # Rolling-origin temporal evaluation & conformal intervals
  decision/                    # PromptProfile, constraints, snapshot catalog, deterministic optimizer
  router/                      # Groq/OpenRouter live routing, fallback & simulation
frontend/                      # Next.js 15 + TypeScript + Tailwind web interface
tests/                         # Unit & API integration tests (pytest)
data/                          # Raw (master_environmental_dataset.csv) and processed parquet tables
reports/                       # Data dictionary, quality checks, model card, figures
```

## License

Original project code is provided under the MIT License in [LICENSE](./LICENSE). Dataset attribution and terms are documented separately in [DATA_USAGE.md](./DATA_USAGE.md).
