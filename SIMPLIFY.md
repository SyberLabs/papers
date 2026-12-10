# Simplification pass (branch `claude/nice-sagan-aqw29m`)

The result is **1.15x fewer lines (22,421 on `main` -> 19,488 on this head, after round 4), not the
2-4x asked for.** Most of the remaining code is the
method record for pre-registered results whose inputs are not in the repo (29 GB of grokking
traces, raw generations, a copyrighted corpus, live data snapshots). I could not rerun those
instruments, so I did not rewrite them. Papers, figures and result files were left as they were.

## Before / after

Counts use `git ls-files '*.py' | xargs cat | wc -l` and `lizard -l python --csv` on the same files.
Decision points are the sum of (CCN - 1).

| | before (e925ed6) | after round 1 | change |
|---|---|---|---|
| Python LOC | 22,421 | 17,924 | -4,497 (1.25x) |
| Python files | 144 | 120 | -24 |
| Functions | 764 | 672 | -92 |
| Decision points | 2,121 | 1,789 | -332 (1.19x) |
| Functions over CC 10 | 49 | 43 | -6 |

## Abstractions questioned

- **grokking: 6 phase-1 scripts and 3 fit modules.** Deleted `rg_flow`, `run_low_modulus_sweep` and `test_backlog_hypothesis`: they had hard-coded `D:/` paths and no callers. Deleted `trace_enrichment`: its input traces are not in the repo. `scaling_study` and `fit_competition` became one candidate-law table in `corrected_scaling_law`. `analysis/phase1_figures.py` draws the four phase-1 figures. The four phase-1 scripts it was folded from (`log_exponent_collapse`, `test_algorithmic_basin_theory`, `transition_zone_visualization`, `hound_dog_analysis`) were deleted in round 1 and restored verbatim from `main` in round 4, as the only generators of committed results (see "Round 4").
- **grokking `survival_fit`:** three hand-written design matrices became one `Design` Literal and a `DESIGNS` table.
- **DTBR `config/` package:** collapsed into one `config.py`. Distributions are now a pydantic union tagged by `kind`.
- **DTBR samplers:** `agents`, `environment` and `distributions` are now one `sampling.py` that uses `match`/`assert_never`.
- **DTBR behavior models:** baseline, backfire and linear now share one `_additive(variant: Literal[...])` in place of two boolean flags. The model registry is kept because the funnel experiments register into it.
- **green-hypercube `strategies/`:** 9 files plus a registry became `strategies.py` with a single `STRATEGY_KINDS` table. `utils/` (logging, rng, cache) became `utils.py`. Package `__init__` re-exports were removed.
- **green-hypercube Duke loader:** deleted the bulk-archive download and parse path. It was unreachable because the USDA site blocks unattended downloads.
- **green-hypercube CLI:** one `_out_dir` helper. `sweep` is now table-driven (param -> config section). The coupling file-name logic is flatter.
- **DTBR CLI:** the artifact dump is one table. `demo` reuses its seeded baseline run instead of running it twice.
- **vital-language:** one `load_rated()` replaces 5 copies of the ratings, key and longrun loader. Deleted `frontier_imitation/analyze.py`: it read `.txt` files that were never committed and `analyze2.py` superseded it. Deleted `series_from_text`: it had no caller.
- **Kept, and why:**
  - grokking phase-2 instruments (`order_parameter_compare`, `sheaf_order_parameter`, `logical_cells`, `sharpening`, `adjudicate_deep5`, `train_grokking_traces`): pre-registered, and their trace inputs are absent.
  - DTBR `experiments`/`experiments_h3`: pre-registered H1/H3 runs.
  - DTBR `write_report`'s unused `model_comparison` section: the committed `experiment_001_report.md` contains it.

## Complexity hotspots (lizard CCN)

| Function | before | after |
|---|---|---|
| `scaling_study.diagnostic_summary` | 31 | deleted |
| `analysis/test_algorithmic_basin_theory.test_empirical_family_assignment` | 19 | 19 (deleted in round 1, restored unedited in round 4) |
| `survival_fit.fit_aft` | 19 | 12 |
| `agents.sample` (DTBR) | 18 | `sample_agents` 7 + `_apply_correlations` 11 |
| `distributions.sample_distribution` (DTBR) | 10 | 10 (now `match` + `assert_never`) |
| green-hypercube `cli.sweep` | 9 | 4 |
| green-hypercube `cli.m2_ladder_cmd` | 12 | 9 |
| green-hypercube `cli.coupling` | 9 | 10 (one more condition from the file-name helper) |
| `order_parameter_compare.render_markdown` | 75 | 75 (not touched, see below) |
| `adjudicate_deep5.main` | 42 | 42 (not touched) |
| vital-language `analyze_study.main` | 27 | 27 (not touched) |

## Lint and type gate

`./check.sh` runs three things:

- `ruff check .` with the root `pyproject.toml`: C901 8, PLR1702 3, PLR0915 30, PLR0913 4, PLR0912 8, PLR0911 4, and the ANN, SIM, RET, PIE, UP, B, F, E and I rule groups.
- `mypy --strict` on the files that pass it.
- `pytest` in every project that has a `tests/` directory: `DTBR`, `green-hypercube`, `grokking-scaling-theory` and `vital-language`.

Legacy files are on a per-file ratchet under `[tool.ruff.lint.per-file-ignores]`. Each of the 81 files lists only the codes it breaks today. Remove entries as files are fixed and never add codes. The `STRICT` file lists in `check.sh` only grow.

## Verified

- `./check.sh`: ruff passes, mypy strict passes on 14 files, and the tests pass:
  - DTBR: 37 before, 37 after.
  - green-hypercube: 30 before, 30 after.
  - vital-language: 6 before, 6 after.
- I regenerated outputs from a baseline export and from this branch and diffed them, ignoring paths and timestamps:
  - grokking: `beta_diagnostic`, `survival_fit`, `logical_cells` and `sheaf_order_parameter` print the same output. All committed figures are byte-identical, including the four from `phase1_figures.py`. `corrected_scaling_law` prints the same output except two empty "trace coverage" sections and a prose "workflow status" block, which were dropped.
  - DTBR: `demo`, `run`, `scenario low_capacity` and `experiment001` (small N) give identical CSV, JSON, PNG and report output.
  - green-hypercube on `configs/default.yaml`: `info`, `run`, `controls`, `coupling` (default, `--control --multivariate`, `--residual-reward --control --multivariate`), `sweep` and `m2-ladder` give identical CSVs and printed tables.
  - tok: the toy pipeline and the validator give identical output.
  - vital-language `probe_metrics_vs_vitality.py`: identical output on a synthetic study fixture. The other four loader scripts need model downloads and the uncommitted `study/` ratings, so I only parsed and linted them.
- **Not verified:** anything that needs the absent traces, live APIs or the corpus (grokking phase 2, `train_grokking_traces`, green-hypercube live configs and `matched-genuine`, most vital-language scripts).

## Remaining work

- **Censoring bug (fixed in this PR; result pending a rerun):** `survival_fit.select_runs` listed p=31 as censored, but `fit_aft` treated every row with a `grokking_epoch` as an event, so p=31 entered the fit as an exact event at tau=20000. `fit_aft` now takes the event/censored split from `select_runs` and censors at `max_epochs` (fixed in the round answering the outside review at e44e55c). The "-2.04" exponent in `SURVIVAL_FIT_RESULTS.md` was computed with the old calculation and awaits the owner's rerun of `python -m grokking_scaling_theory.survival_fit`. It is marked as historical and superseded there and in each other file that quotes it, and the interpretations that depended on it are withdrawn until the rerun exists (round answering the outside review at 6672107). The local-sources-only variant "-1.82" in `HOUND_DOG_FINDINGS.md` has no generator in the tree; it is marked historical, unverified and superseded.
- **Broken at baseline:** `expanded_scaling_validation.py` cannot run from this tree (it needs an
  absent `examples/` tree). It was deleted in round 2 and restored verbatim from `main` in round 4 as
  the only generator of committed results (see "Round 4").
- **Large untouched instruments:**
  - `order_parameter_compare.py` (892 lines, `render_markdown` CC 75)
  - `sheaf_order_parameter.py` (562)
  - `experiments_h3.py` (558)
  - `train_grokking_traces.py` (592)

  Each is a pre-registered method record. Rewriting one needs its inputs, so the output can be diffed.
- **green-hypercube `strategies.py`:** constructors take untyped `**params` from YAML (ruff ANN401). The next step is a pydantic union of strategy configs keyed by `kind`.
- **vital-language `scripts/`:** most remaining LOC and ratchet entries. Each script defines its own `degen` template regex, and the regexes differ, so sharing them would change results.

## Round 2 (2026-12-07, owner-approved cut)

- **Deleted `grokking-scaling-theory/analysis/expanded_scaling_validation.py`** (-609 lines incl. its
  ratchet entry). It could not run: it needs an `examples/` tree that is not in the repo. Its outputs
  stay as they were: `EXPANDED_SCALING_VALIDATION.md` and `expanded_scaling_runs.csv` (which
  `beta_diagnostic` reads). The script that produced them is at
  https://github.com/SyberLabs/papers/blob/e925ed6/grokking-scaling-theory/analysis/expanded_scaling_validation.py
  (`main` before this PR). Nothing else imported it.
  **Reversed in round 4:** the script is the only generator of those committed results, so it was
  restored verbatim from `main` (see "Round 4").
- No research result, paper, figure or data file changed. The `survival_fit` finding above is
  still open and unchanged.

| (same commands as above) | round 1 end | round 2 end | original (e925ed6) |
|---|---|---|---|
| Python LOC | 17,924 | 17,316 | 22,421 (1.29x smaller cumulative) |
| Python files | 120 | 119 | 144 |
| Functions | 672 | 657 | 764 |
| Decision points | 1,789 | 1,761 | 2,121 |
| Functions over CC 10 | 43 | 43 | 49 |

Verified: `./check.sh` passes (ruff; mypy strict on the same 14 files; DTBR 37, green-hypercube 30,
vital-language 6 tests passed). Removed URLs: none (nothing is served).

## Round 3 (2026-12-08)

Collapse structure only; no feature removed and no research result changed.

- **green-hypercube `builder.py`:** `_cooccurrence_graph` and `_association_graph` were the same
  Jaccard-graph code over a different column. Both now call one `_shared_graph` (-20 lines).
- **green-hypercube `phylo_community.py`:** the clade and genus enrichment loops were copies. They
  now share one `enrich()` closure; the random draws happen in the same order (-10 lines).
- Checked: `run` and `phylo-community` on `configs/default.yaml` give byte-identical CSVs and PNGs
  before and after (only the output path in `config.used.yaml` differs). `./check.sh` passes
  (ruff, mypy strict on the same 14 files, DTBR 37, green-hypercube 30, vital-language 6).
- Duplicate scan (`jscpd --min-lines 8`): 0.77% of lines are duplicated. The rest are vital-language
  scripts that need model downloads and uncommitted ratings to check, and live-download paths in
  `data/ingest.py`; I left them.

| (same commands as above) | round 2 end | round 3 end | original (e925ed6) |
|---|---|---|---|
| Python LOC | 17,316 | 17,286 | 22,421 (1.30x smaller cumulative) |
| Python files | 119 | 119 | 144 |

**This repo can't reach 2x without removing research code.** Candidates for the owner:

| Candidate | Lines | Note |
| --- | ---: | --- |
| `grokking-scaling-theory/` code here duplicates the separate `SyberLabs/grokking-scaling-theory` repo (which has its own 6,418-line copy) | 6,364 (after round 4) | Keep one home. This copy is the public one (`papers` is public, the other repo is private), so removing it removes public access. |
| vital-language exploratory `scripts/` (17 one-off analysis scripts) | 1,832 | Outputs back interim findings in `docs/FINDINGS.md`. |
| DTBR `experiments_h3.py` (H3 runs) | 556 | Pre-registered. |

Removing the grokking copy alone gives 13,124 lines (1.71x). Adding the vital-language scripts gives
11,292 (1.99x); adding DTBR H3 as well gives 10,736 (2.09x). (Rechecked after round 4 from 19,488
lines: the projections are unchanged because the restored scripts sit inside the grokking copy.)

## Round 4 (2026-12-08): generators of committed results restored

- Restored verbatim from `main` (e925ed6), unedited, as the only generators of committed results:
  `grokking-scaling-theory/analysis/expanded_scaling_validation.py`, `hound_dog_analysis.py`,
  `transition_zone_visualization.py`, `log_exponent_collapse.py` and `test_algorithmic_basin_theory.py`.
  The last two are restored without certainty that they are the only generators: `phase1_figures.py`
  also draws their figures, but that was not re-checked. All five are excluded from ruff in the root
  `pyproject.toml` so they stay identical to the code that produced the results.
- `run_low_modulus_sweep.py` stays deleted (owner decision pending). It wrote to a hard-coded path
  outside the repository and ran a generator that was never in it, so rows 7 to 12 of
  `data/empirical_scaling_runs.csv` (`source=local_sweep`) have no in-repository generator.
- `DTBR` and `vital-language` now declare `requires-python = ">=3.11"`: the refactor uses
  `typing.assert_never` and `datetime.UTC`, which need Python 3.11.
- Nothing was re-run in round 4 and `./check.sh` was not run. No committed result file changed.

| (same `wc -l` command as above) | round 3 end | round 4 end | original (e925ed6) |
|---|---|---|---|
| Python LOC | 17,286 | 19,488 | 22,421 (1.15x smaller cumulative) |
| Python files | 119 | 124 | 144 |

Functions and decision points were not recounted in round 4 (lizard was not available).
