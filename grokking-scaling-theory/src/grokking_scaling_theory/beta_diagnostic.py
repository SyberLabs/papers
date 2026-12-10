"""The weight-decay exponent as a bottleneck diagnostic.

``beta_eff = -d log(tau) / d log(wd)`` from trace-backed runs: near 1 means
cleanup-limited, near 0 formation-limited, in between a crossover. See
``paper/BETA_BOTTLENECK_SECTION.md``.

    python -m grokking_scaling_theory.beta_diagnostic
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

DEFAULT_TABLE = Path(__file__).resolve().parents[2] / "analysis" / "expanded_scaling_runs.csv"
LadderKey = tuple[str, str, int]
Ladders = dict[LadderKey, dict[float, float]]


@dataclass(frozen=True)
class BetaEstimate:
    group: str
    architecture: str
    modulus: int
    wd_low: float
    wd_high: float
    beta: float
    kind: Literal["pairwise", "ladder"]
    n_points: int


@dataclass(frozen=True)
class ArchSummary:
    n: int
    beta_mean: float
    beta_std: float
    dbeta_dlogp: float | None


def _parse(row: dict[str, str]) -> tuple[LadderKey, float, float] | None:
    try:
        tau, wd, p = float(row["grokking_epoch"]), float(row["weight_decay"]), int(row["modulus"])
    except (KeyError, ValueError):
        return None
    return (row.get("group", "unknown"), row.get("architecture", "unknown"), p), wd, tau


def load_ladders(csv_path: Path = DEFAULT_TABLE, measured_only: bool = True) -> Ladders:
    """(group, architecture, modulus) -> {wd: tau}."""
    ladders: Ladders = {}
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            parsed = _parse(row)
            if parsed is None or (measured_only and row.get("measured", "True").strip().lower() != "true"):
                continue
            key, wd, tau = parsed
            ladders.setdefault(key, {})[wd] = tau
    return ladders


def pairwise_betas(ladders: Ladders) -> list[BetaEstimate]:
    """Local slopes between adjacent weight-decay points at fixed modulus."""
    out = []
    for (group, arch, p), ladder in sorted(ladders.items()):
        wds = sorted(ladder)
        for w1, w2 in zip(wds, wds[1:], strict=False):
            beta = -np.log(ladder[w2] / ladder[w1]) / np.log(w2 / w1)
            out.append(BetaEstimate(group, arch, p, w1, w2, float(beta), "pairwise", 2))
    return out


def ladder_betas(ladders: Ladders) -> list[BetaEstimate]:
    """Least-squares beta over full ladders with at least three points."""
    out = []
    for (group, arch, p), ladder in sorted(ladders.items()):
        if len(ladder) < 3:
            continue
        wds = np.array(sorted(ladder))
        taus = np.array([ladder[w] for w in wds])
        X = np.column_stack([np.ones_like(wds), -np.log(wds)])
        coef, *_ = np.linalg.lstsq(X, np.log(taus), rcond=None)
        out.append(BetaEstimate(group, arch, p, float(wds[0]), float(wds[-1]), float(coef[1]), "ladder", len(wds)))
    return out


def architecture_summary(estimates: list[BetaEstimate]) -> dict[str, ArchSummary]:
    """Mean/std of pairwise beta per architecture, plus the slope against log p."""
    by_arch: dict[str, list[BetaEstimate]] = {}
    for est in estimates:
        if est.kind == "pairwise":
            by_arch.setdefault(est.architecture, []).append(est)
    summary = {}
    for arch, ests in sorted(by_arch.items()):
        betas = np.array([e.beta for e in ests])
        moduli = np.array([e.modulus for e in ests], dtype=float)
        slope = float(np.polyfit(np.log(moduli), betas, 1)[0]) if len(set(moduli)) >= 2 else None
        summary[arch] = ArchSummary(len(ests), float(np.mean(betas)), float(np.std(betas)), slope)
    return summary


def classify(beta_mean: float, beta_std: float) -> str:
    if beta_std > 0.15:
        return "indeterminate (spread too large)"
    if beta_mean >= 0.95:
        return "cleanup-limited (M-gated)"
    if beta_mean <= 0.25:
        return "formation-limited (R-gated)"
    return "crossover (clocks comparable)"


def format_report(estimates: list[BetaEstimate], summary: dict[str, ArchSummary]) -> str:
    lines = [
        "=" * 78,
        " WEIGHT-DECAY EXPONENT AS BOTTLENECK DIAGNOSTIC",
        "   beta_eff = -d log(tau) / d log(wd), trace-backed points only",
        "=" * 78,
        f" {'group':16s} {'arch':9s} {'p':>4s} {'wd range':>12s} {'beta':>7s} {'kind':>9s}",
    ]
    lines += [
        f" {e.group:16s} {e.architecture:9s} {e.modulus:4d}"
        f" {e.wd_low:5.2f}->{e.wd_high:4.2f} {e.beta:7.3f} {e.kind:>9s}"
        for e in estimates
    ]
    lines.append("-" * 78)
    for arch, s in summary.items():
        trend = "" if s.dbeta_dlogp is None else f"  d(beta)/d(log p) = {s.dbeta_dlogp:+.3f}"
        lines.append(
            f" {arch:9s} beta = {s.beta_mean:.3f} +/- {s.beta_std:.3f}"
            f" (n={s.n})  -> {classify(s.beta_mean, s.beta_std)}{trend}"
        )
    lines.append("=" * 78)
    return "\n".join(lines)


def main(csv_path: Path = DEFAULT_TABLE) -> None:
    ladders = load_ladders(csv_path)
    estimates = pairwise_betas(ladders) + ladder_betas(ladders)
    print(format_report(estimates, architecture_summary(estimates)))


if __name__ == "__main__":
    main()
