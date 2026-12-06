# Data use and provenance declaration

This declaration applies to the dataset files shipped with VERDE, including:

- `data/raw/master_environmental_dataset.csv`
- `data/raw/router_dataset_openai_gpt-oss-120b.jsonl`
- derived tables under `data/processed/`

The environmental table contains model benchmarks, reported latency, and infrastructure-related fields. Its energy values are estimates derived from power, utilization, and request-duration assumptions; they are not direct per-request energy-meter readings. The prompt table is used to derive domain, reasoning-need, and visible-answer-length labels. These derived labels inherit the source data's limitations and licensing obligations.

The repository does not include verified upstream source URLs, complete attribution, or license terms for these input datasets. **No permission to redistribute, commercially use, or create derivative datasets is asserted here.** The MIT license in `LICENSE` covers only original VERDE code and does not apply to datasets, model names, benchmark names, or third-party marks.

Before downloading, using, redistributing, or publishing results from these data, users must identify each upstream source and independently verify its current terms, attribution requirements, privacy constraints, and any restrictions on derived data. If those terms cannot be established, do not redistribute or use the affected data. Add source URLs, access dates, license/terms references, and any required attribution to this declaration when verified.

VERDE supports both deterministic simulation mode (no external provider calls) and optional live provider routing via Groq/OpenRouter when API keys are configured in `.env`. Users remain responsible for handling local prompt and dataset content in accordance with applicable permissions and policies.
