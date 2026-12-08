# Acting under uncertainty without licensing unsupported claims

*OSAHR research retrospective · Report IV · 8 December 2026 · Internal-review draft*

**Sources:** Experiment 05: [Frozen experiment record](https://github.com/SyberLabs/OSAHR_Cell/blob/7293e278ef30047b780a91ec56301395c0119805/liquid-osahr-experiment-05/EXPERIMENT_REPORT.md); Experiment 06: [Frozen experiment record](https://github.com/SyberLabs/OSAHR_Cell/blob/7293e278ef30047b780a91ec56301395c0119805/liquid-osahr-experiment-06/EXPERIMENT_REPORT.md).

## Abstract

The preceding studies motivate separating action selection from the authority to make directional causal claims. Experiment 05 defines a claim-status grammar; its confirmatory study remains unexecuted. Experiment 06 embeds a deterministic controller and semantic legality gate into a small synthetic network-control study.

## Experiment 05 — formulation and instrument check only

The registered confirmatory horizon is 22 s, seed 110518. It has **not been executed**. The only reported instrument check reuses the 04 holdout at 3 s, with 20 independent scenarios.

| Goal-utility claim status, epsilon=0 | Count |
|---|---:|
| Outcome unknown | 8 |
| Admit | 4 |
| Hold unresolved | 6 |
| Reject | 2 |

Among expressed outcomes, illegal promotion rates were 0.08333 for 04 strict and 0.16667 for global alpha=1, both with wide reported intervals. These values exercise the instrument; they are not 05 confirmatory evidence.

## Experiment 06 — NetworkBrain

The frozen confirmatory study uses root seed 260826, horizon 60 s, three scenarios and two nested replicates. The file-backed vault constrains legal routing matches; a deterministic controller selects among legal matches at unresolved claim status. A load-penalty mixture is a stand-in for the earlier neural trust ensemble, not the CfC checkpoint. No language model was used in the confirmatory runs.

| Arm | MAE versus oracle | Illegal promotion rate if point effect claimed |
|---|---:|---:|
| Scalar semantic | 0.0565 | 1/3 |
| Vault-gated semantic | 0.0767 | 1/3 |
| Brain-at-hold | 0.0689 | 1/3 |

The scalar arm had the lowest MAE but could route critical tasks through an edge the vault forbids. In the long-outage scenario, the ensemble disagreed in sign even though each arm's point estimate matched the negative oracle sign. The controller could act among legal alternatives, but the directed effect remained unlicensed.

## Interpretation and limits

Legality, predictive fidelity, action selection and causal-claim authorization are distinct. The small scenario count precludes general performance claims; the experiment does not show superior Brain prediction or an LLM benefit. Experiment 05 remains a research design, not a completed result.

## Reproduction and future work

Preserve the grammar, original freeze, seeds, vault policies, controller code and workbench inputs. The future 05 execution requires a separately authorized budget and its registered protocol. Recompute 06 from the exact source tree; verify illegal-promotion scoring separately from actual routing legality. No deployment or external validation is claimed.
