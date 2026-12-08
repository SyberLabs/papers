# Goal-aware control under resource disruption

*OSAHR research retrospective · Report I · 8 December 2026 · Internal-review draft*

**Source:** [Frozen experiment record](https://github.com/SyberLabs/OSAHR_Cell/blob/7293e278ef30047b780a91ec56301395c0119805/osahr-6g/osahr_6g_experiment_release/EXPERIMENT_REPORT.md). All figures are transcribed from the archived experiment report; no new simulation was performed.

## Abstract

Can a controller that accounts for task utility and urgency preserve more application value than generic QoS or throughput-first routing during heterogeneous edge-resource disruption? In an abstract adaptive RAN/MEC model, semantic routing improved timely goal utility and critical-task completion relative to task-agnostic QoS during a 15-second outage. The comparison with throughput-first was inconclusive; the no-outage control showed essentially no advantage. The result is conditional on scarcity and on the synthetic model, not evidence of field performance.

## Method

The OSAHR kernel represents typed relational state and stochastic rewrite channels. Task-conditioned routing, mobility, congestion, and edge failures jointly evolve. The principal experiment includes 30 independent trajectories per policy, 90 total. The no-outage and 27-second outage controls each use 20 runs per policy. Timely utility and critical-task deadline success are evaluated separately.

## Results

| Policy, 15 s outage | Timely goal utility | Critical deadline success |
|---|---:|---:|
| Semantic | 0.8264 | 0.9052 |
| Throughput-first | 0.7995 | 0.8698 |
| Task-agnostic QoS | 0.7895 | 0.8521 |

| Contrast | Difference | 95% bootstrap CI |
|---|---:|---|
| Semantic – QoS, utility | +0.0369 | [0.0071, 0.0677] |
| Semantic – QoS, critical success | +0.0531 | [0.0142, 0.0930] |
| Semantic – throughput, utility | +0.0269 | [-0.0019, 0.0574] |
| Semantic – throughput, critical success | +0.0354 | [-0.0032, 0.0757] |

No-outage utility was 0.8778 versus 0.8783 for semantic versus throughput. Severe-outage means favored semantic routing, but uncertainty was wide.

## Interpretation and limits

**MEASURED:** within this model, the semantic–QoS contrasts exclude zero at the reported interval level. **INFERRED:** task conditioning may be valuable where resources must be triaged. No universal advantage, calibrated RF model, or real-network improvement is established. The original study is exploratory; multiplicity and model assumptions should be reviewed before journal submission.

## Reproduction

Use the pinned source tree, not the current kernel; follow the original report's run instructions and compare its raw replicate CSVs and checksums. Preserve the simulation, policies, configuration, outputs, and environment description. A clean-room rerun and independent statistical check remain outstanding.
