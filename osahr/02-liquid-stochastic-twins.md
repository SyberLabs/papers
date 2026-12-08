# Liquid neural state and stochastic graph rewrites

*OSAHR research retrospective · Report II · 8 December 2026 · Internal-review draft*

**Sources:** Experiment 01: [Frozen experiment record](https://github.com/SyberLabs/OSAHR_Cell/blob/7293e278ef30047b780a91ec56301395c0119805/liquid-osahr-experiment-01/EXPERIMENT_REPORT.md); 02A: [Frozen experiment record](https://github.com/SyberLabs/OSAHR_Cell/blob/7293e278ef30047b780a91ec56301395c0119805/liquid-osahr-experiment-02a/liquid-osahr-experiment-02a/EXPERIMENT_REPORT.md); 02B: [Frozen experiment record](https://github.com/SyberLabs/OSAHR_Cell/blob/7293e278ef30047b780a91ec56301395c0119805/liquid-osahr-experiment-02b/liquid-osahr-exp02b-stage-final/EXPERIMENT_REPORT.md). Numerical results are drawn from these reports, not independently recomputed.

## Abstract

Three synthetic studies investigate whether irregular-time neural intensity estimation can improve a typed stochastic digital twin. Experiment 01 establishes a piecewise-constant bridge; 02A implements a bidirectional topology-coupled hybrid process; 02B constrains the neural component to bounded residual corrections to a mechanistic prior. Across these studies, factual prediction and intervention-effect fidelity repeatedly diverge.

## 01 — conservative intensity bridge

A recurrent estimator consumes irregular telemetry and produces marked event intensities. OSAHR executes graph rewrites under a piecewise-constant event law. CfC performed best on in-distribution and pure observation-sparsity likelihood, including an approximately parameter-matched GRU comparison and three training seeds. GRU performed better under larger physical distribution shifts.

The downstream bridge used six independent scenarios per regime, two nested stochastic replicates and common random numbers. In the paired-sparse setting, the oracle's semantic-minus-throughput utility contrast was +0.024278 (95% scenario-bootstrap CI [0.013359, 0.034541]); CfC's policy-effect MAE was 0.024058, versus 0.043334 for matched GRU. However, matched GRU had lower goal-utility distribution MAE (0.071622 versus CfC 0.073459). In-distribution, matched GRU had lower policy-effect error (0.035121 versus CfC 0.042414). These small-scenario comparisons are exploratory. Likelihood improvement did not ensure downstream causal fidelity.

## 02A — bidirectional hybrid state

Continuous neural state evolves conditioned on graph topology; bounded hazard heads govern event times; typed graph rewrites commit legal structural transitions; an event-specific jump updates affected neural state. Rejected thinning candidates do not commit state. Exactness is conditional on the declared bounded stochastic law, not on real physical accuracy.

| Model | Held-out ID normalized MAE | log-RMSE |
|---|---:|---:|
| CfC closed loop | 0.04962 | 0.14363 |
| CfC without jump map | 0.04166 | 0.11978 |
| GRU closed loop | 0.04486 | 0.12629 |

No-jump and frozen-open-loop ablations recovered oracle intervention effects better in several regimes. The learned feedback loop is therefore a possible source of recursively amplified model misspecification, not an automatic improvement.

## 02B — mechanistic residual and calibration

A 14,280-parameter topology-coupled CfC residual corrects a mechanistic hazard inside a certified bound. Trust alpha=0 is an exact runtime identity to the mechanism; alpha=1 uses the full residual. The calibration set consists of 18 independent synthetic scenarios. A new 400-trajectory holdout was frozen after an earlier pilot had been inspected.

| Trust | Validation hazard NMAE | Calibration intervention MAE |
|---|---:|---:|
| 0 | 0.024672 | 0.04813 |
| 0.25 | 0.022669 | 0.08711 |
| 0.50 | 0.020564 | 0.07499 |
| 0.75 | 0.018451 | 0.10345 |
| 1 | 0.017399 | 0.10515 |

Predictive selection favored alpha=1; intervention selection favored alpha=0 in all 18 leave-one-scenario-out folds and 96.67% of 20,000 stratified bootstrap recalibrations. No single alpha dominated across holdout regimes and estimands. The residual improves factual hazard identification without establishing a universally better intervention model.

## Claim boundary

These are synthetic teacher/surrogate experiments, not RF-calibrated digital twins, standards-conformance tests, or field studies. Scenario-level inference, not trajectory-level pseudoreplication, is the relevant statistical unit. Model identification and intervention accuracy must be reported separately. The archived PR reports pre-existing snapshot-model-hash failures in 02A/02B tests; reproduce and document those failures rather than silently repairing frozen results.

## Reproduction

Preserve original pre-registration records, seeds, checkpoints, datasets, source and frozen checksums. Reproduce each release from its pinned tree with its own documented environment. Verify all reported tables from raw outputs, including the distinction between the inspected pilot and untouched 02B holdout, before external submission.
