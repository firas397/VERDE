import type { RouteResponse } from "@/lib/types";

interface DecisionReceiptProps {
  result: RouteResponse;
}

function formatDelta(val: number, unit: string, digits = 3): string {
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(digits)} ${unit}`;
}

export function DecisionReceipt({ result }: DecisionReceiptProps) {
  const winner = result.candidates.find(
    (c) =>
      c.model === result.router.used_model && c.api_id === result.router.used_api_id
  );
  const b0 = result.baseline_comparison;

  if (result.status !== "RECOMMENDED" || !result.router.used_model || !winner) {
    return (
      <section className="rounded-xl border border-red-200 bg-surface p-6">
        <div className="flex items-center justify-between gap-2">
          <span className="rounded bg-red-50 px-2.5 py-1 font-mono text-xs font-semibold text-red-800">
            {result.status}
          </span>
          <span className="font-mono text-xs text-muted">
            router: {result.router.status}
          </span>
        </div>
        <p className="mt-3 text-sm text-ink">{result.explanation}</p>
        {result.router.fallback_reason && (
          <p className="mt-2 text-xs text-red-800">{result.router.fallback_reason}</p>
        )}
        {result.relaxation_advice.length > 0 && (
          <ul className="mt-4 space-y-1 border-t border-border pt-3 text-xs text-muted">
            {result.relaxation_advice.map((line) => (
              <li key={line} className="font-mono">
                {line}
              </li>
            ))}
          </ul>
        )}
      </section>
    );
  }

  const metrics = [
    {
      label: "Energy",
      value: `${winner.energy_wh.toFixed(3)} Wh`,
      delta: b0 ? formatDelta(b0.energy_delta_wh, "Wh") : null,
      provenance: result.provenance.energy,
    },
    {
      label: "Carbon",
      value: `${winner.carbon_gco2e.toFixed(3)} gCO2e`,
      delta: b0 ? formatDelta(b0.carbon_delta_gco2e, "g") : null,
      provenance: result.provenance.carbon,
    },
    {
      label: "Water (Site)",
      value: `${winner.water_site_ml.toFixed(3)} mL`,
      delta: b0 ? formatDelta(b0.water_site_delta_ml, "mL") : null,
      provenance: result.provenance.water_site,
    },
    {
      label: "Water (Source)",
      value: `${winner.water_source_ml.toFixed(3)} mL`,
      delta: b0 ? formatDelta(b0.water_source_delta_ml, "mL") : null,
      provenance: result.provenance.water_source,
    },
    {
      label: "TTFT Latency",
      value: `${winner.latency_s.toFixed(2)} s`,
      delta: b0 ? formatDelta(b0.latency_delta_s, "s", 2) : null,
      provenance: result.provenance.latency,
    },
  ];

  return (
    <section className="space-y-5">
      <div className="rounded-xl border border-forest/30 bg-surface p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-forest">
              {result.routing_mode === "manual"
                ? "Manually Pinned Model"
                : "Recommended Candidate"}
            </div>
            <h2 className="mt-1 text-xl font-semibold text-ink">
              {result.router.used_model}
            </h2>
            <p className="mt-0.5 font-mono text-xs text-muted">
              {result.router.used_api_id} · {winner.company} via {winner.host} ·
              snapshot {winner.snapshot_date}
            </p>
          </div>
          <div className="text-right font-mono text-xs text-muted">
            <div>{result.router.status}</div>
            <div>{result.router.client_latency_ms.toFixed(2)} ms overhead</div>
          </div>
        </div>

        {result.router.fallback_triggered && result.router.fallback_reason && (
          <div className="mt-4 rounded-lg border border-amber-300/70 bg-amber-50/70 px-3.5 py-2 text-xs text-amber-950">
            {result.router.fallback_reason}
          </div>
        )}

        <p className="mt-4 text-sm leading-relaxed text-muted">{result.explanation}</p>
      </div>

      <div className="rounded-xl border border-border bg-surface p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 pb-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
            Environmental & Latency Receipt
          </h3>
          {b0 && (
            <span className="text-xs text-muted">
              Deltas vs feasible high-quality baseline{" "}
              <span className="font-medium text-ink">{b0.baseline_model}</span>
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-5">
          {metrics.map((m) => (
            <div
              key={m.label}
              className="rounded-lg border border-border bg-canvas/50 p-3.5"
            >
              <div className="text-xs text-muted">{m.label}</div>
              <div className="mt-1 font-mono text-lg font-semibold text-ink">
                {m.value}
              </div>
              {m.delta && (
                <div
                  className={`mt-0.5 font-mono text-xs ${
                    m.delta.startsWith("-") ? "text-forest" : "text-muted"
                  }`}
                >
                  {m.delta}
                </div>
              )}
              <div className="mt-2 truncate font-mono text-[10px] text-muted/80" title={m.provenance}>
                {m.provenance}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="rounded-xl border border-border bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
            {result.router.live_call
              ? `Live Response (${result.router.provider ?? "provider"} · ${result.router.provider_model_id ?? ""})`
              : "Simulated Router Output"}
          </h3>
          <div className="flex flex-wrap gap-3 font-mono text-[11px] text-muted">
            {result.router.live_call && result.router.prompt_tokens !== null && (
              <span>
                tokens: {result.router.prompt_tokens} in /{" "}
                {result.router.completion_tokens ?? 0} out
              </span>
            )}
            <span>{result.provenance.router}</span>
          </div>
        </div>
        <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg border border-border bg-canvas p-4 font-mono text-xs leading-relaxed text-ink">
          {result.router.response_text}
        </pre>
      </div>
    </section>
  );
}
