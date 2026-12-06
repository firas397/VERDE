# VERDE — Environmental Energy Model Card (Phase 3)

## Intended use and provenance
- Energy is a snapshot-derived estimate based on documented infrastructure assumptions, not metered per API call.
- Latency is a reported measurement at the catalog snapshot date.
- The deterministic selector uses dated catalog values and does not load an energy or latency ML artifact.
- Forecast models are evaluated offline only; results do not imply performance outside the reported historical horizon.

## Rolling-origin forecast evaluation (+30/+60/+90 days)
Rows are constructed from observations available at each origin. Each horizon model is trained on prior origin-to-target examples. The baseline is persistence (latest observation available at the same origin), not a historical group median.
Candidate `RandomForest(depth=12)`: The candidate did not beat persistence at any tested horizon and is not retained.

| horizon_days | model | mae | rmse | r2 |
| --- | --- | --- | --- | --- |
| 30 | Baseline-Persistence | 0.4604 | 1.0389 | 0.9332 |
| 30 | RandomForest(depth=12) | 0.7333 | 1.5387 | 0.9171 |
| 60 | Baseline-Persistence | 0.4122 | 0.9358 | 0.9482 |
| 60 | RandomForest(depth=12) | 0.8389 | 1.6262 | 0.9268 |
| 90 | Baseline-Persistence | 0.2808 | 0.5422 | 0.9813 |
| 90 | RandomForest(depth=12) | 0.7680 | 1.3076 | 0.9602 |

## Prediction intervals
Residual quantiles are calibrated using earlier rolling origins and coverage is evaluated on later origins. Short-bucket results are shown explicitly below; each row reports its calibration and evaluation sample sizes.

| horizon_days | model | length | calibration_rows | evaluation_rows | q_low | q_high | empirical_coverage | mean_interval_width |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | Baseline-Persistence | Short | 580 | 638 | -5.6732 | 0.6236 | 0.9138 | 3.1405 |
| 30 | RandomForest(depth=12) | Short | 580 | 638 | -2.3245 | 1.3599 | 0.9138 | 2.9355 |
| 60 | Baseline-Persistence | Short | 3269 | 638 | -1.8288 | 1.9295 | 1.0000 | 3.2227 |
| 60 | RandomForest(depth=12) | Short | 3269 | 638 | -2.6729 | 3.0730 | 0.8793 | 4.9848 |
| 90 | Baseline-Persistence | Short | 1716 | 638 | -1.0527 | 0.8140 | 0.9138 | 1.6506 |
| 90 | RandomForest(depth=12) | Short | 1716 | 638 | -1.2349 | 3.0391 | 0.9216 | 4.0159 |

Intervals summarize historical residual coverage and are not a universal guarantee under source, provider, or infrastructure changes. Snapshot observations are not a live service guarantee.
