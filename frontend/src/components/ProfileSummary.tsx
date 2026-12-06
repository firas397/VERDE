import type { PromptProfile } from "@/lib/types";

interface ProfileSummaryProps {
  profile: PromptProfile;
  thresholdTau: number;
}

export function ProfileSummary({ profile, thresholdTau }: ProfileSummaryProps) {
  const selectionUncertain = profile.uncertain_fields.filter(
    (f) => f === "domain" || f === "reasoning_need"
  );

  return (
    <section className="rounded-xl border border-border bg-surface p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2 pb-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-muted">
          Prompt Profile
        </h2>
        <span className="font-mono text-xs text-muted">
          quality floor ratio {profile.effective_quality_ratio.toFixed(2)} (tau{" "}
          {thresholdTau.toFixed(2)})
        </span>
      </div>

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <div>
          <div className="text-xs text-muted">Effective Domain</div>
          <div className="mt-1 text-base font-semibold capitalize text-ink">
            {profile.effective_domain}
          </div>
          <div className="mt-0.5 text-xs text-muted">
            {profile.manual_fields.includes("domain")
              ? "manual override"
              : profile.domain === "uncertain"
                ? "uncertain fallback"
                : "calibrated analyzer"}
          </div>
        </div>

        <div>
          <div className="text-xs text-muted">Reasoning Need</div>
          <div className="mt-1 text-base font-semibold capitalize text-ink">
            {profile.effective_reasoning_need}
          </div>
          <div className="mt-0.5 text-xs text-muted">
            {profile.manual_fields.includes("reasoning_need")
              ? "manual override"
              : profile.reasoning_need === "uncertain"
                ? "conservative fallback"
                : "calibrated analyzer"}
          </div>
        </div>

        <div>
          <div className="text-xs text-muted">Input Bucket</div>
          <div className="mt-1 text-base font-semibold text-ink">
            {profile.length_bucket}
          </div>
          <div className="mt-0.5 font-mono text-xs text-muted">
            ~{profile.query_length_tokens} tokens
          </div>
        </div>

        <div>
          <div className="text-xs text-muted">Expected Output</div>
          <div className="mt-1 text-base font-semibold capitalize text-ink">
            {profile.expected_output_length_bucket}
          </div>
          <div className="mt-0.5 text-xs text-muted">
            {profile.manual_fields.includes("expected_output_length_bucket")
              ? "manual override"
              : "transparency only"}
          </div>
        </div>
      </div>

      {selectionUncertain.length > 0 && (
        <div className="mt-4 rounded-lg border border-amber-300/70 bg-amber-50/70 px-3.5 py-2.5 text-xs text-amber-950">
          Analyzer confidence fell below the calibrated threshold for{" "}
          <span className="font-mono font-medium">{selectionUncertain.join(", ")}</span>.
          VERDE applied the conservative profile ({profile.effective_domain} /{" "}
          {profile.effective_reasoning_need} reasoning) and raised the quality ratio from{" "}
          {profile.base_quality_ratio.toFixed(2)} to{" "}
          {profile.effective_quality_ratio.toFixed(2)}.
        </div>
      )}

      <div className="mt-4 flex flex-wrap gap-4 border-t border-border pt-3 text-xs text-muted">
        {Object.entries(profile.head_confidence).map(([head, conf]) => (
          <span key={head} className="font-mono">
            {head.replace(/_/g, " ")}: {(conf * 100).toFixed(0)}%
          </span>
        ))}
      </div>
    </section>
  );
}
