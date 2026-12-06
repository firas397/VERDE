# VERDE — End-to-End Demo Guide

This guide covers both the automated CLI demonstration and the 90-second UI recording walkthrough.

## 1. Automated CLI Demo

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\demo_e2e.py
```

What it demonstrates automatically:
1. Loads `master_environmental_dataset.csv`-backed snapshot catalogs (`Short` bucket).
2. Evaluates a simple factual prompt (`"What is the capital of France?"`) -> selects a fast, low-energy model (e.g., `GPT-4.1 mini`).
3. Evaluates a complex math proof -> automatically switches to a higher-capability reasoning model (e.g., `Grok 3 mini Reasoning (high)`).
4. Demonstrates manual pinning (`selected_model`) and explicit constraint refusal (`NO_FEASIBLE_CANDIDATE`).

---

## 2. Live Web UI Demo Script (for Screen Recording)

Start the backend and frontend in two terminals:

Terminal 1 (FastAPI):
```powershell
.\.venv\Scripts\uvicorn.exe src.api.main:app --reload --port 8000
```

Terminal 2 (Next.js):
```powershell
cd frontend
npm run dev
```

Open `http://localhost:3000` and record the following 4 steps (~90 seconds):

1. **Overview (10s):** Show the VERDE header (`Catalog 2025-09-10 to 2026-11-18`) and the **Model** selector dropdown containing all catalog models.
2. **Simple Prompt Auto-Switch (25s):**
   - Pick a heavy model in the dropdown (for example, `Claude 4.1 Opus · Anthropic`), keeping **Lock model** unchecked.
   - Click the **Simple fact** preset (`"What is the capital of France?"`) and click **Evaluate and route**.
   - Highlight how the **Model** dropdown automatically switches down to the lighter model, prints the live response, and displays the energy/carbon/water savings receipt vs baseline.
3. **Complex Prompt Auto-Switch (25s):**
   - Click **Math proof** (`"Prove that there are infinitely many primes congruent to 3 mod 4."`) and click **Evaluate and route**.
   - Show the **Model** dropdown automatically switching up to a qualified reasoning model and printing the proof.
4. **Candidate Ledger Inspection (20s):**
   - Scroll to the **Candidate Ledger** table and toggle **Feasible only** to show transparent `Pareto`, `Feasible`, and `Rejected` classifications and snapshot provenance.
