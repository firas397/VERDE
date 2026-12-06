"use client";

import { useState } from "react";
import type { Candidate } from "@/lib/types";

interface CandidatesLedgerProps {
  candidates: Candidate[];
  primaryBenchmark: string | null;
  thresholdTau: number;
}

export function CandidatesLedger({
  candidates,
  primaryBenchmark,
  thresholdTau,
}: CandidatesLedgerProps) {
  const [feasibleOnly, setFeasibleOnly] = useState<boolean>(false);

  if (candidates.length === 0) return null;

  const visible = feasibleOnly ? candidates.filter((c) => c.feasible) : candidates;

  // Compute SVG Pareto scatter dimensions
  const plotted = candidates.filter((c) => c.quality_score !== null);
  const maxEnergy = Math.max(1, ...plotted.map((c) => c.energy_wh));
  const maxQuality = Math.max(100, thresholdTau, ...plotted.map((c) => c.quality_score ?? 0));
  const minQuality = Math.min(0, ...plotted.map((c) => c.quality_score ?? 0));

  const W = 560;
  const H = 220;
  const pad = { top: 16, right: 20, bottom: 30, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xScale = (e: number) => pad.left + (e / maxEnergy) * plotW;
  const yScale = (q: number) =>
    pad.top + plotH - ((q - minQuality) / Math.max(1e-6, maxQuality - minQuality)) * plotH;

  return (
    <section className="rounded-xl border border-border bg-surface p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted">
            Candidate Ledger & Pareto Frontier
          </h2>
          <p className="mt-0.5 text-xs text-muted">
            {candidates.filter((c) => c.feasible).length} feasible of {candidates.length}{" "}
            active candidates · benchmark{" "}
            <span className="font-medium text-ink">
              {primaryBenchmark ?? "N/A"}
            </span>
          </p>
        </div>

        <label className="flex cursor-pointer items-center gap-2 text-xs text-ink">
          <input
            type="checkbox"
            checked={feasibleOnly}
            onChange={(e) => setFeasibleOnly(e.target.checked)}
            className="accent-forest"
          />
          Feasible only
        </label>
      </div>

      {plotted.length > 0 && (
        <div className="mb-5 overflow-x-auto rounded-lg border border-border bg-canvas/50 p-3">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-52 w-full max-w-2xl"
            role="img"
            aria-label="Quality versus Energy Pareto scatter plot"
          >
            <line
              x1={pad.left}
              y1={pad.top + plotH}
              x2={pad.left + plotW}
              y2={pad.top + plotH}
              stroke="#CBD5CE"
            />
            <line
              x1={pad.left}
              y1={pad.top}
              x2={pad.left}
              y2={pad.top + plotH}
              stroke="#CBD5CE"
            />
            {thresholdTau > 0 && (
              <line
                x1={pad.left}
                y1={yScale(thresholdTau)}
                x2={pad.left + plotW}
                y2={yScale(thresholdTau)}
                stroke="#B42318"
                strokeDasharray="4 4"
                strokeWidth={1}
              />
            )}
            {plotted.map((c) => {
              const cx = xScale(c.energy_wh);
              const cy = yScale(c.quality_score ?? 0);
              const fill = c.pareto_optimal
                ? "#245236"
                : c.feasible
                  ? "#3B7A57"
                  : "#A6B2AA";
              const r = c.pareto_optimal ? 5.5 : 3.5;
              return (
                <circle
                  key={`${c.model}-${c.api_id}`}
                  cx={cx}
                  cy={cy}
                  r={r}
                  fill={fill}
                  fillOpacity={c.feasible ? 0.9 : 0.45}
                  stroke={c.pareto_optimal ? "#132119" : "none"}
                  strokeWidth={1.2}
                >
                  <title>
                    {`${c.model}: ${c.energy_wh.toFixed(3)} Wh, Q=${(c.quality_score ?? 0).toFixed(1)}`}
                  </title>
                </circle>
              );
            })}
            <text x={pad.left + plotW / 2} y={H - 6} textAnchor="middle" fontSize="10" fill="#58685E">
              Snapshot Energy (Wh)
            </text>
            <text x={12} y={pad.top + 8} fontSize="10" fill="#58685E">
              Q
            </text>
          </svg>
          <div className="mt-1 flex flex-wrap gap-4 px-2 text-[11px] text-muted">
            <span>Dark green: Pareto-optimal</span>
            <span>Medium green: Feasible</span>
            <span>Grey: Rejected</span>
            <span>Dashed red: tau = {thresholdTau.toFixed(1)}</span>
          </div>
        </div>
      )}

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-border text-muted">
              <th className="py-2 pr-3 font-medium">Model</th>
              <th className="py-2 pr-3 font-medium">Provider</th>
              <th className="py-2 pr-3 font-medium">Status</th>
              <th className="py-2 pr-3 text-right font-medium">Quality</th>
              <th className="py-2 pr-3 text-right font-medium">Energy (Wh)</th>
              <th className="py-2 pr-3 text-right font-medium">TTFT (s)</th>
              <th className="py-2 pr-3 text-right font-medium">Carbon (g)</th>
              <th className="py-2 pr-3 text-right font-medium">Water Site/Src (mL)</th>
              <th className="py-2 font-medium">Notes</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border/70">
            {visible.map((c) => (
              <tr key={`${c.model}-${c.api_id}`} className="hover:bg-canvas/60">
                <td className="py-2 pr-3 font-medium text-ink">
                  <div>{c.model}</div>
                  <div className="font-mono text-[10px] text-muted">{c.api_id}</div>
                </td>
                <td className="py-2 pr-3 text-muted">
                  {c.company} / {c.host}
                </td>
                <td className="py-2 pr-3">
                  {c.pareto_optimal ? (
                    <span className="rounded bg-forest-soft px-1.5 py-0.5 font-mono text-[10px] font-semibold text-forest">
                      Pareto
                    </span>
                  ) : c.feasible ? (
                    <span className="rounded bg-canvas px-1.5 py-0.5 font-mono text-[10px] text-ink">
                      Feasible
                    </span>
                  ) : (
                    <span className="font-mono text-[10px] text-muted">Rejected</span>
                  )}
                </td>
                <td className="py-2 pr-3 text-right font-mono">
                  {c.quality_score !== null ? c.quality_score.toFixed(1) : "—"}
                </td>
                <td className="py-2 pr-3 text-right font-mono">
                  {c.energy_wh.toFixed(3)}
                </td>
                <td className="py-2 pr-3 text-right font-mono">
                  {c.latency_s.toFixed(2)}
                </td>
                <td className="py-2 pr-3 text-right font-mono">
                  {c.carbon_gco2e.toFixed(3)}
                </td>
                <td className="py-2 pr-3 text-right font-mono">
                  {c.water_site_ml.toFixed(2)} / {c.water_source_ml.toFixed(2)}
                </td>
                <td className="py-2 text-[11px] text-muted">
                  {c.rejection_reasons.length > 0
                    ? c.rejection_reasons.join("; ")
                    : `snapshot ${c.snapshot_date}`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
