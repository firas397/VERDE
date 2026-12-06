"""Reproducible end-to-end demonstration of VERDE adaptive routing and impact accounting."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.schemas import RouteRequest
from src.api.service import VerdeService


def _print_section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def main() -> None:
    service = VerdeService(project_root=ROOT)
    options = service.get_options()
    print(f"VERDE Catalog loaded: {len(options.models)} short-bucket models")
    print(f"Snapshot range: {options.snapshot_min_date} to {options.snapshot_max_date}")
    print(f"Live providers configured: {options.live_providers_configured or ['simulation-only']}")

    mode = "auto"

    # 1. Simple prompt -> adaptive low-complexity switch
    _print_section("1. Simple Prompt (Adaptive Auto-Route)")
    low_res = service.route(
        RouteRequest(
            prompt="What is the capital of France?",
            execution_mode=mode,
            max_tokens=128,
        )
    )
    print(f"Routing mode: {low_res.routing_mode} | Status: {low_res.router.status}")
    print(
        f"Selected Model: {low_res.router.used_model} "
        f"({low_res.recommended_company} via {low_res.recommended_host})"
    )
    if low_res.baseline_comparison:
        b0 = low_res.baseline_comparison
        print(
            f"Savings vs {b0.baseline_model}: "
            f"{b0.energy_delta_wh:+.3f} Wh | {b0.carbon_delta_gco2e:+.3f} gCO2e | "
            f"{b0.latency_delta_s:+.2f} s TTFT"
        )
    print(f"Response preview: {low_res.router.response_text[:200]}")

    # 2. Complex proof -> adaptive higher-capability switch
    _print_section("2. Complex Math Proof (Adaptive Auto-Switch)")
    high_res = service.route(
        RouteRequest(
            prompt=(
                "Prove by mathematical induction and modular arithmetic that there are "
                "infinitely many primes congruent to 3 mod 4."
            ),
            execution_mode=mode,
            max_tokens=200,
        )
    )
    print(f"Routing mode: {high_res.routing_mode} | Status: {high_res.router.status}")
    print(
        f"Switched Model: {high_res.router.used_model} "
        f"({high_res.recommended_company} via {high_res.recommended_host})"
    )
    if high_res.baseline_comparison:
        b0 = high_res.baseline_comparison
        print(
            f"Savings vs {b0.baseline_model}: "
            f"{b0.energy_delta_wh:+.3f} Wh | {b0.carbon_delta_gco2e:+.3f} gCO2e | "
            f"{b0.latency_delta_s:+.2f} s TTFT"
        )
    print(f"Response preview: {high_res.router.response_text[:200]}")

    # 3. Impossible constraints -> explicit refusal
    _print_section("3. Impossible Constraints (Explicit Refusal)")
    refused = service.route(
        RouteRequest(
            prompt="Design a distributed consensus protocol.",
            domain="coding",
            min_quality_ratio=0.99,
            max_latency_s=0.01,
            max_energy_wh=0.001,
            execution_mode="simulation",
        )
    )
    print(f"Decision status: {refused.status} | Router status: {refused.router.status}")
    for line in refused.relaxation_advice[:3]:
        print(f"  - {line}")


if __name__ == "__main__":
    main()
