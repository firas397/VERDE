"use client";

import { useState } from "react";
import type { Candidate } from "@/lib/types";

interface CandidatesLedgerProps {
  candidates: Candidate[];
  primaryBenchmark: string | null;
}

export function CandidatesLedger({
  candidates,
  primaryBenchmark,
}: CandidatesLedgerProps) {
  const [feasibleOnly, setFeasibleOnly] = useState<boolean>(false);

  if (candidates.length === 0) return null;

  const visible = feasibleOnly ? candidates.filter((c) => c.feasible) : candidates;

  return (
    <section className="rounded-xl border border-border bg-surface p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted">
            Candidate Ledger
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
