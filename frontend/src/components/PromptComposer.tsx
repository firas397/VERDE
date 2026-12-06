"use client";

import { useState } from "react";
import type {
  CatalogOptions,
  DomainOption,
  ExecutionMode,
  OutputLengthOption,
  ReasoningOption,
  RiskTolerance,
  RouteRequest,
} from "@/lib/types";

interface PromptComposerProps {
  options: CatalogOptions | null;
  loading: boolean;
  onSubmit: (payload: RouteRequest) => void;
}

const PRESETS: Array<{ label: string; prompt: string }> = [
  {
    label: "Coding task",
    prompt: "Write a Python function to validate and clean a CSV dataset with unit tests.",
  },
  {
    label: "Math proof",
    prompt: "Prove that there are infinitely many primes congruent to 3 mod 4.",
  },
  {
    label: "Infrastructure analysis",
    prompt: "Explain how datacenter PUE and WUE affect lifecycle emissions of LLM inference.",
  },
  {
    label: "Long audit prompt",
    prompt: "Summarize and audit the architecture of a distributed database system. ".repeat(85).trim(),
  },
];

export function PromptComposer({ options, loading, onSubmit }: PromptComposerProps) {
  const [prompt, setPrompt] = useState<string>(PRESETS[0].prompt);
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);

  const [domain, setDomain] = useState<DomainOption | "">("");
  const [reasoningLevel, setReasoningLevel] = useState<ReasoningOption | "">("");
  const [outputLength, setOutputLength] = useState<OutputLengthOption | "">("");
  const [minQualityRatio, setMinQualityRatio] = useState<number>(0.8);
  const [maxLatencyS, setMaxLatencyS] = useState<string>("");
  const [maxEnergyWh, setMaxEnergyWh] = useState<string>("");
  const [maxCarbonG, setMaxCarbonG] = useState<string>("");
  const [riskTolerance, setRiskTolerance] = useState<RiskTolerance>("prudent");
  const [executionMode, setExecutionMode] = useState<ExecutionMode>("auto");
  const [allowedCompanies, setAllowedCompanies] = useState<string[]>([]);
  const [allowedHosts, setAllowedHosts] = useState<string[]>([]);
  const [unavailableText, setUnavailableText] = useState<string>("");

  function toggleSelection(list: string[], value: string, setter: (next: string[]) => void) {
    setter(list.includes(value) ? list.filter((item) => item !== value) : [...list, value]);
  }

  function handleFormSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!prompt.trim() || loading) return;

    const parsePositive = (raw: string): number | null => {
      const val = Number(raw);
      return raw.trim() !== "" && Number.isFinite(val) && val > 0 ? val : null;
    };

    onSubmit({
      prompt,
      domain: domain === "" ? null : domain,
      reasoning_level: reasoningLevel === "" ? null : reasoningLevel,
      expected_output_length_bucket: outputLength === "" ? null : outputLength,
      min_quality_ratio: minQualityRatio,
      max_latency_s: parsePositive(maxLatencyS),
      max_energy_wh: parsePositive(maxEnergyWh),
      max_carbon_gco2e: parsePositive(maxCarbonG),
      allowed_companies: allowedCompanies,
      allowed_hosts: allowedHosts,
      risk_tolerance: riskTolerance,
      unavailable_models: unavailableText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
      execution_mode: executionMode,
    });
  }

  return (
    <form
      onSubmit={handleFormSubmit}
      className="rounded-xl border border-border bg-surface p-6 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
        <label htmlFor="prompt-input" className="text-sm font-medium text-ink">
          Prompt
        </label>
        <div className="flex flex-wrap gap-1.5">
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => setPrompt(preset.prompt)}
              className="rounded-md border border-border bg-canvas px-2.5 py-1 text-xs text-muted transition hover:border-forest hover:text-ink"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <textarea
        id="prompt-input"
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        rows={4}
        placeholder="Enter a prompt to profile, filter, and route..."
        className="w-full rounded-lg border border-border bg-canvas/60 px-3.5 py-2.5 text-sm text-ink placeholder:text-muted/70 focus:border-forest focus:bg-surface focus:outline-none"
      />

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          onClick={() => setShowAdvanced((prev) => !prev)}
          className="text-xs font-medium text-muted underline-offset-4 hover:text-ink hover:underline"
        >
          {showAdvanced ? "Hide constraints and overrides" : "Constraints and overrides"}
        </button>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5 text-xs text-muted">
            <span>Execution:</span>
            <select
              value={executionMode}
              onChange={(e) => setExecutionMode(e.target.value as ExecutionMode)}
              className="rounded-md border border-border bg-surface px-2 py-1 text-xs text-ink"
            >
              <option value="auto">
                Auto ({options?.live_providers_configured?.length ? `Live: ${options.live_providers_configured.join(", ")}` : "Simulation"})
              </option>
              <option value="live">Live API</option>
              <option value="simulation">Simulation</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={loading || !prompt.trim()}
            className="rounded-lg bg-forest px-5 py-2.5 text-sm font-medium text-white transition hover:bg-forest/90 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Evaluating candidates..." : "Evaluate and route"}
          </button>
        </div>
      </div>

      {showAdvanced && (
        <div className="mt-5 space-y-5 border-t border-border pt-5 text-sm">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Domain override
              </label>
              <select
                value={domain}
                onChange={(e) => setDomain(e.target.value as DomainOption | "")}
                className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm text-ink"
              >
                <option value="">Automatic (analyzer)</option>
                {(options?.domains ?? ["general", "coding", "math", "science", "writing", "summarization", "reasoning"]).map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Reasoning need
              </label>
              <select
                value={reasoningLevel}
                onChange={(e) => setReasoningLevel(e.target.value as ReasoningOption | "")}
                className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm text-ink"
              >
                <option value="">Automatic (analyzer)</option>
                {(options?.reasoning_levels ?? ["any", "low", "medium", "high"]).map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Expected output length
              </label>
              <select
                value={outputLength}
                onChange={(e) => setOutputLength(e.target.value as OutputLengthOption | "")}
                className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm text-ink"
              >
                <option value="">Automatic (analyzer)</option>
                {(options?.output_length_buckets ?? ["short", "medium", "long"]).map((b) => (
                  <option key={b} value={b}>
                    {b}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Quality ratio ({minQualityRatio.toFixed(2)})
              </label>
              <input
                type="range"
                min={0.5}
                max={1.0}
                step={0.02}
                value={minQualityRatio}
                onChange={(e) => setMinQualityRatio(Number(e.target.value))}
                className="w-full accent-forest"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Max TTFT (s)
              </label>
              <input
                type="number"
                min={0}
                step={0.5}
                placeholder="No limit"
                value={maxLatencyS}
                onChange={(e) => setMaxLatencyS(e.target.value)}
                className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm font-mono"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Max energy (Wh)
              </label>
              <input
                type="number"
                min={0}
                step={0.5}
                placeholder="No limit"
                value={maxEnergyWh}
                onChange={(e) => setMaxEnergyWh(e.target.value)}
                className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm font-mono"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Risk tolerance
              </label>
              <div className="flex rounded-md border border-border bg-canvas p-0.5 text-xs">
                {(["prudent", "standard"] as RiskTolerance[]).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setRiskTolerance(mode)}
                    className={`flex-1 rounded py-1 font-medium capitalize transition ${
                      riskTolerance === mode
                        ? "bg-surface text-ink shadow-sm"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    {mode}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Max carbon (gCO2e)
              </label>
              <input
                type="number"
                min={0}
                step={0.5}
                placeholder="No limit"
                value={maxCarbonG}
                onChange={(e) => setMaxCarbonG(e.target.value)}
                className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm font-mono"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">
                Simulate unavailable models (comma-separated)
              </label>
              <input
                type="text"
                placeholder="e.g. Grok 3 mini Reasoning (high)"
                value={unavailableText}
                onChange={(e) => setUnavailableText(e.target.value)}
                className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm"
              />
            </div>
          </div>

          {options && (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <span className="mb-1.5 block text-xs font-medium text-muted">
                  Allowed companies (empty = all)
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {options.companies.map((company) => {
                    const active = allowedCompanies.includes(company);
                    return (
                      <button
                        key={company}
                        type="button"
                        onClick={() =>
                          toggleSelection(allowedCompanies, company, setAllowedCompanies)
                        }
                        className={`rounded-md border px-2 py-0.5 text-xs transition ${
                          active
                            ? "border-forest bg-forest-soft text-forest font-medium"
                            : "border-border bg-canvas text-muted hover:text-ink"
                        }`}
                      >
                        {company}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <span className="mb-1.5 block text-xs font-medium text-muted">
                  Allowed hosts (empty = all)
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {options.hosts.map((host) => {
                    const active = allowedHosts.includes(host);
                    return (
                      <button
                        key={host}
                        type="button"
                        onClick={() => toggleSelection(allowedHosts, host, setAllowedHosts)}
                        className={`rounded-md border px-2 py-0.5 text-xs transition ${
                          active
                            ? "border-forest bg-forest-soft text-forest font-medium"
                            : "border-border bg-canvas text-muted hover:text-ink"
                        }`}
                      >
                        {host}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </form>
  );
}
