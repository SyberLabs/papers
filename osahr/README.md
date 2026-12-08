# OSAHR: research retrospective

**Status:** Internal-review drafts prepared from existing experiment records, 8 December 2026. Not peer reviewed; no new experiments or independent replication are claimed.

This series consolidates OSAHR's synthetic stochastic graph-rewrite studies before the active implementation tree is simplified. It preserves negative, mixed and unresolved results rather than presenting the research as a sequence of successes.

| Report | Original experiments | Status |
|---|---|---|
| [I — Goal-aware control under disruption](01-semantic-control.md) | 6G | Exploratory mechanistic simulation |
| [II — Liquid neural state and stochastic graph rewrites](02-liquid-stochastic-twins.md) | 01, 02A, 02B | Executed synthetic studies |
| [III — Query-conditioned trust and failure to transport](03-query-conditioned-trust.md) | 03, 04 | Frozen-data reanalysis; separate synthetic confirmatory study |
| [IV — Acting under uncertainty without licensing unsupported claims](04-claim-licensing-and-control.md) | 05, 06 | 05 formulation only; 06 executed synthetic study |

## Scientific trajectory

Goal-aware network decisions → neural intensity estimation → closed-loop model misspecification → divergence between factual and intervention fidelity → conditional trust that fails to transport → explicit uncertainty and claim authorization.

## Evidence and preservation

- [Original OSAHR source tree](https://github.com/SyberLabs/OSAHR_Cell/tree/7293e278ef30047b780a91ec56301395c0119805), pinned to the pre-retirement base of [OSAHR #40](https://github.com/SyberLabs/OSAHR_Cell/pull/40).
- Each report links its original technical record, which retains methods, detailed results, and reproduction directions. The source tree is authoritative; this series is editorial synthesis.
- Before retirement, establish a durable remote archive reference; verify all FROZEN.json and checksum records, data/checkpoint availability, original environments and documented reproduction commands. Preserve known failures in the record. Git links are not themselves an independently verified archive.
- Verify numeric transcriptions against raw artifacts, inspect original figures and regenerate them only in a separate reproducible derivative. Independently review primary references before external submission. Do not alter original frozen artifacts.
- Distinguish synthetic exactness conditional on model assumptions from external validity. No study here demonstrates real-world RAN deployment performance. Never present the unexecuted 05 confirmation as completed.

## Retirement criterion

Research retirement means moving completed experiments out of the active development tree only after durable archival and reviewed documentation. The active kernel and any workbench dependencies must retain their existing behavior. This draft series does not certify those gates or approve retirement.
