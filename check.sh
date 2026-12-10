#!/usr/bin/env bash
# Repo-wide gate: lint (ruff), strict typing for files that are clean (mypy), tests.
# Add a file to STRICT once it passes mypy --strict; never remove one.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD

ruff check .

strict() {  # strict <project dir> <files...>
  (cd "$1" && shift && MYPYPATH=src mypy --config-file "$ROOT/pyproject.toml" "$@")
}
strict grokking-scaling-theory src/grokking_scaling_theory/{corrected_scaling_law,survival_fit,beta_diagnostic}.py \
  analysis/phase1_figures.py
strict DTBR dtbr_mc/{config,sampling,behavior,simulation,calibration}.py
strict green-hypercube greenhypercube/{strategies,utils}.py greenhypercube/data/{duke,duke_offline}.py
strict vital-language vitality/study/rated.py

for project in DTBR green-hypercube grokking-scaling-theory vital-language; do
  (cd "$project" && python -m pytest -q -p no:cacheprovider tests)
done
