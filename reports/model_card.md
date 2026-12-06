# VERDE — Environmental Energy Model Card (Phase 3)

## Target & Features
- **Target:** `Mean Combined Energy (Wh)` (Wh per request)
- **Selected Model:** `RandomForest(depth=12) [full_causal]`
- **ML beats naïve historical baseline (val / test):** `True` / `True`
- **Leakage Policy:** Strictly excluded power draw, GPU utilization, same-row latency/throughput, Carbon/Water deterministic formulas, and billion-prompt projections. Causal lag features use strictly `< SnapshotDate` observations only.

## Chronological Split Results (Untouched Test: 2026-08-03 → 2026-11-18)
| feature_set | model | mae | rmse | r2 | mdape_pct |
| --- | --- | --- | --- | --- | --- |
| full_causal | Ridge(alpha=100.0) | 0.1524 | 0.3429 | 0.9971 | 3.1672 |
| full_causal | HistGB(lr=0.05,depth=6) | 0.1532 | 0.3186 | 0.9975 | 2.1253 |
| full_causal | Ridge(alpha=10.0) | 0.1673 | 0.3605 | 0.9968 | 3.3711 |
| full_causal | RandomForest(depth=12) | 0.1701 | 0.3502 | 0.9970 | 1.7437 |
| full_causal | Ridge(alpha=1.0) | 0.1718 | 0.3649 | 0.9967 | 3.4522 |
| full_causal | HistGB(lr=0.1,depth=8) | 0.1817 | 0.4100 | 0.9958 | 2.5039 |
| full_causal | RandomForest(depth=20) | 0.1988 | 0.3787 | 0.9964 | 2.2931 |
| full_causal | XGBoost(lr=0.05,depth=5) | 0.3124 | 0.8441 | 0.9823 | 2.7085 |

## Rolling-Origin Temporal Backtest Mean (Horizons +30/+60/+90d)
| horizon_days | model | mae | rmse | r2 |
| --- | --- | --- | --- | --- |
| 30 | Baseline-Median | 1.2902 | 2.6502 | 0.8104 |
| 30 | RandomForest(depth=12) | 0.2129 | 0.5438 | 0.9854 |
| 60 | Baseline-Median | 1.7072 | 3.3555 | 0.7098 |
| 60 | RandomForest(depth=12) | 0.2118 | 0.5473 | 0.9859 |
| 90 | Baseline-Median | 2.0645 | 4.0344 | 0.5947 |
| 90 | RandomForest(depth=12) | 0.2032 | 0.5361 | 0.9859 |

## Predictive Uncertainty (90% Split-Conformal by Prompt Length on Test)
| segment_by | segment_value | n | empirical_coverage | mean_width_wh | median_width_wh |
| --- | --- | --- | --- | --- | --- |
| ALL | ALL | 9006 | 0.9109 | 1.2871 | 1.6153 |
| length | Long | 5616 | 0.8983 | 1.5896 | 1.6153 |
| length | Medium | 1650 | 0.9085 | 0.6939 | 0.7284 |
| length | Short | 1740 | 0.9540 | 0.8734 | 0.9297 |

## Known Limits
- Energy in the underlying dataset is modeled from hardware power, utilization, and request duration, not metered directly per API call.
- Conformal intervals quantify empirical residual spread on historical snapshots, not a universal guarantee under sudden infrastructure changes.
