# VERDE

VERDE is a reproducible, ML-assisted LLM model-selection prototype. It analyzes an incoming prompt, forms a typed profile, applies hard feasibility constraints to the latest available catalog snapshot, and deterministically selects the lowest-energy feasible candidate. The current router is a **simulation**: it does not call an LLM provider.

## What the system does

1. A calibrated prompt analyzer predicts a canonical domain, reasoning need, and expected visible-answer length.
2. The prompt's input length is mapped separately to the catalog's `Short`, `Medium`, `Long`, or `Extra Long` bucket.
3. Explicit user settings override analyzer predictions field by field. Analyzer uncertainty falls back to `general` domain and `high` reasoning need; lower selection-head confidence raises the quality floor (`tau`).
4. The selector keeps deterministic benchmark selection, feasibility filtering, and energy minimization. It does not use a learned model router.
5. Candidate energy is a snapshot-derived estimate based on documented infrastructure inputs, not a directly metered per-request value. TTFT is a catalog observation. The UI and receipt show the corresponding snapshot date. Carbon and water are derived deterministically from the snapshot energy estimate and catalog infrastructure factors.

Expected output length is not interchangeable with input prompt length. It is currently a profile output for transparency; it does not change the catalog length bucket or request token limit.

## Architecture

```text
prompt
  -> prompt analyzer (domain / reasoning_need / expected_output_length_bucket)
  -> PromptProfile + per-head confidence + uncertain state
  -> manual field overrides
  -> effective domain, reasoning need, quality floor, input-length catalog bucket
  -> snapshot catalog -> hard constraints -> deterministic energy minimization
  -> simulated route + dated provenance receipt
```

The analyzer trains only on `.py` scripts and tabular data. Domain and reasoning heads are retained only when grouped cross-validation shows a positive 95% group-bootstrap interval for macro-F1 improvement over the fold-specific majority classifier. The expected-output-length target measures visible answer text after any `</think>` block, using whitespace word-count buckets (`short` ≤256, `medium` ≤768, `long` >768). These labels are heuristic proxies, not tokenizer token counts.

Environmental energy and latency models are used only for offline horizon-forecast experiments; they are not loaded by the selector. Rolling-origin forecasts are evaluated at +30/+60/+90 days against a persistence baseline (the latest observed value). Residual intervals are calibrated from earlier forecast origins and evaluated on later origins, including Short-specific calibration per horizon when sufficient rows exist. Reports show nominal versus observed coverage and the origin gap; undercoverage or a long gap is a warning, not a basis for a performance claim. These forecasts and intervals are not used to route requests.

## Requirements and setup

Python 3.10+ is recommended. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository expects these source files to exist:

- `data/raw/master_environmental_dataset.csv`
- `data/raw/router_dataset_openai_gpt-oss-120b.jsonl`

Their redistribution terms are not established by this repository; see [DATA_USAGE.md](./DATA_USAGE.md). Do not assume that the code license grants rights to either dataset.

## Reproduce the pipeline

Run commands from the repository root, in order:

```powershell
python -m src.data.run_phase1
python -m src.features.run_phase2
python -m src.features.prepare_prompt_dataset
python -m src.models.train_prompt_analyzer
python -m src.models.train_energy
python -m src.models.train_latency
```

The scripts write cleaned/feature data, evaluation reports, and local artifacts to `data/processed/`, `reports/`, and `artifacts/`. Only the prompt analyzer is retained as a local inference model; energy/latency ML is confined to offline horizon-forecast experiments and is not exported for routing. Model artifacts are ignored by Git; retrain the analyzer after cloning. Prompt analyzer training reports grouped out-of-fold metrics, confidence calibration, and whether each head passed its baseline gate.

Some checked-in forecast reports predate the origin-only evaluation protocol and are marked retired in `reports/model_card.md`. Regenerate them with the commands above before citing horizon metrics or interval coverage.

Run the app after the prompt analyzer artifact has been generated:

### Option A — FastAPI Backend + Next.js Frontend (Recommended)

1. **Start the FastAPI REST API** (from the repository root):
   ```powershell
   .\.venv\Scripts\uvicorn.exe src.api.main:app --reload --port 8000
   ```
   Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

2. **Start the Next.js TypeScript Frontend** (requires Node.js 20+):
   ```powershell
   cd frontend
   copy .env.local.example .env.local
   npm install
   npm run dev
   ```
   Open `http://localhost:3000`.

### Option B — Legacy Streamlit Prototype

```powershell
streamlit run app.py
```

The app is simulation-only. It does not send prompts to external model providers.

## Tests

```powershell
python -m pytest
```

Focused tests cover profile uncertainty and overrides, whether analyzer-selected domains can change the selected model, feasibility filtering, persistence forecasts, and protection against using post-origin observations to construct forecast features.

## Repository map

```text
app.py
src/
  data/          # data cleaning, audit, and exploratory summaries
  features/      # feature construction, prompt labels, and temporal splits
  models/        # prompt analyzer and offline forecast training
  evaluation/    # rolling-origin evaluation and intervals
  decision/      # PromptProfile, constraints, catalog, deterministic selector
  router/        # simulation-only routing
  api/           # FastAPI REST backend (schemas, service, endpoints)
frontend/        # Next.js + TypeScript + Tailwind web interface
tests/           # Python unit and API integration tests
data/            # supplied raw and derived datasets
reports/         # audit, training, and evaluation outputs
```

All Python training, evaluation, utility, and test components are `.py` files; the project does not use Jupyter notebooks.

## License

Original project code is provided under the MIT License in [LICENSE](./LICENSE). Dataset terms remain separate and are described in [DATA_USAGE.md](./DATA_USAGE.md).
