"use client";

import { useEffect, useState } from "react";
import { CandidatesLedger } from "@/components/CandidatesLedger";
import { DecisionReceipt } from "@/components/DecisionReceipt";
import { ProfileSummary } from "@/components/ProfileSummary";
import { PromptComposer } from "@/components/PromptComposer";
import { ApiError, fetchCatalogOptions, routePrompt } from "@/lib/api";
import type { CatalogOptions, RouteRequest, RouteResponse } from "@/lib/types";

export default function HomePage() {
  const [options, setOptions] = useState<CatalogOptions | null>(null);
  const [result, setResult] = useState<RouteResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchCatalogOptions()
      .then(setOptions)
      .catch((err) => {
        const message =
          err instanceof Error ? err.message : "Failed to reach VERDE API.";
        setError(
          `Backend API unavailable (${message}). Ensure FastAPI is running on port 8000.`
        );
      });
  }, []);

  async function handleRoute(payload: RouteRequest) {
    setLoading(true);
    setError(null);
    try {
      const response = await routePrompt(payload);
      setResult(response);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(`API error (${err.status}): ${err.message}`);
      } else {
        setError(
          err instanceof Error ? err.message : "Unexpected error contacting VERDE API."
        );
      }
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="mx-auto max-w-5xl px-4 py-10 sm:px-6">
      <header className="mb-8 border-b border-border pb-6">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <p className="font-mono text-xs uppercase tracking-widest text-forest">
              VERDE · MindShift 3.0
            </p>
            <h1 className="mt-1 text-2xl font-semibold tracking-tight text-ink sm:text-3xl">
              Verified Environmental Routing Decision Engine
            </h1>
          </div>
          {options && (
            <div className="font-mono text-xs text-muted">
              Catalog {options.snapshot_min_date} to {options.snapshot_max_date} ·{" "}
              {options.total_candidates_short} short-bucket candidates
            </div>
          )}
        </div>
        <p className="mt-2 max-w-3xl text-sm text-muted">
          Submit a prompt to build a calibrated task profile, enforce quality and latency
          constraints over dated catalog snapshots, and select the lowest-energy feasible
          model with deterministic carbon and site/source water accounting.
        </p>
      </header>

      <div className="space-y-6">
        <PromptComposer options={options} loading={loading} onSubmit={handleRoute} />

        {error && (
          <div className="rounded-xl border border-red-200 bg-red-50/70 px-4 py-3 text-sm text-red-900">
            {error}
          </div>
        )}

        {result && (
          <>
            <ProfileSummary
              profile={result.profile}
              thresholdTau={result.quality_threshold_tau}
            />
            <DecisionReceipt result={result} />
            <CandidatesLedger
              candidates={result.candidates}
              primaryBenchmark={result.primary_benchmark}
              thresholdTau={result.quality_threshold_tau}
            />
          </>
        )}
      </div>
    </main>
  );
}
