# Query-conditioned trust and failure to transport

*OSAHR research retrospective · Report III · 8 December 2026 · Internal-review draft*

**Sources:** Experiment 03: [Frozen experiment record](https://github.com/SyberLabs/OSAHR_Cell/blob/7293e278ef30047b780a91ec56301395c0119805/liquid-osahr-experiment-03/EXPERIMENT_REPORT.md); Experiment 04: [Frozen experiment record](https://github.com/SyberLabs/OSAHR_Cell/blob/7293e278ef30047b780a91ec56301395c0119805/liquid-osahr-experiment-04/EXPERIMENT_REPORT.md).

## Abstract

If predictive and intervention trust differ, can a regime- and estimand-conditioned selector improve the fidelity of a stochastic twin? Experiment 03 reanalyzes frozen 02B trajectories; Experiment 04 tests a new same-horizon, multi-query calibration. The selector identified non-scalar trust in calibration but did not establish improved macro-level intervention accuracy on new scenarios.

## Experiment 03 — reanalysis, no new simulation

A frozen selection rule uses the original calibration objective in supported regime/query cells, otherwise falling back to the mechanism. Scenario-level bootstrap inference used 50,000 resamples. Goal-utility effect error is the primary endpoint.

| Selector | Macro MAE | 95% CI |
|---|---:|---|
| Strict conditional | 0.08161 | [0.03853, 0.13263] |
| Global alpha=0 | 0.09301 | [0.04967, 0.14387] |
| Global alpha=1 | 0.08225 | [0.03744, 0.13732] |

The paired strict-minus-mechanistic contrast was -0.01140, CI [-0.02963, 0.00000], unresolved. The ID cell improved (-0.04561, CI [-0.10541, -0.00305]); other cells either fell back or used the mechanism. The ID choice depended on a predictive tie-break, not a unique intervention optimum. Holdout-fitted exploratory selectors are not confirmatory results.

## Experiment 04 — a new synthetic study

Same-horizon calibration (3 s; root seed 440318) considered three estimands. The new confirmatory seed was 880419. Calibration identified different alpha values across regimes and queries, but the field did not transport reliably.

| Selector | Goal-utility macro MAE | 95% CI |
|---|---:|---|
| Strict conditional | 0.06497 | [0.03452, 0.09667] |
| Global alpha=0 | 0.05498 | [0.02690, 0.08452] |
| Global alpha=1 | 0.05053 | [0.02274, 0.08067] |

The paired contrast was +0.00998, CI [-0.00268, 0.02571]. The point estimate favored the mechanism; the interval included zero. Critical-success and latency comparisons were also unresolved. Sparse expressed intervention effects at the 3 s horizon limit inference.

## Interpretation

**MEASURED:** calibration identifies different trust values; neither frozen selector establishes macro improvement against the mechanistic baseline. **INFERRED:** estimating a point trust coefficient from limited scenarios may be inadequate for robust intervention decisions. **PROPOSED:** longer horizons, more independent physical scenarios, and uncertainty over model trust should be examined before introducing a learned trust controller.

## Reproduction

The 03 result is a reanalysis of frozen 02B data, not an independent new simulation. Preserve calibration JSON and raw arm trajectories. Keep 04 seed and protocol separate, reproduce scenario-level aggregation, and never select alpha using the confirmatory table. Original artifact checks and independent recomputation remain required.
