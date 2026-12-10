"""Censoring-aware scaling fits: log-normal AFT (Tobit regression in log space).

    log tau_i = x_i . theta + sigma * eps_i,   eps_i ~ N(0, 1)

Rows with an observed time add the normal density; rows without one add the
survival probability at their budget. Reported q and beta follow the
``tau = C * p^a / ((log p)^q * wd^beta)`` sign convention.

    python -m grokking_scaling_theory.survival_fit
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import optimize, stats

from grokking_scaling_theory.corrected_scaling_law import (
    DEFAULT_RUN_TABLE,
    Run,
    fit_runs,
    load_default_dataset,
)

Design = Literal["free", "fixed_p2", "power_only"]
Array = np.ndarray


def _ones(p: Array) -> Array:
    return np.ones_like(p)


# design -> (columns, parameter names, sign flips into the q/beta > 0 convention, log-p offset)
DESIGNS: dict[Design, tuple[Callable[[Array, Array], list[Array]], list[str], list[float], float]] = {
    "free": (
        lambda p, wd: [_ones(p), np.log(p), np.log(np.log(p)), -np.log(wd)],
        ["log_C", "a", "q", "beta"],
        [1.0, 1.0, -1.0, 1.0],
        0.0,
    ),
    "fixed_p2": (
        lambda p, wd: [_ones(p), np.log(np.log(p)), -np.log(wd)],
        ["log_C", "q", "beta"],
        [1.0, -1.0, 1.0],
        2.0,
    ),
    "power_only": (
        lambda p, wd: [_ones(p), np.log(p), -np.log(wd)],
        ["log_C", "a", "beta"],
        [1.0, 1.0, 1.0],
        0.0,
    ),
}


def _is_censored(run: Run) -> bool:
    # Only explicit markers count: published anchors store max_epochs == grokking_epoch.
    return "censored" in run.notes.lower() or run.grokking_epoch is None


def select_runs(runs: list[Run], modulus_range: tuple[int, int]) -> tuple[list[Run], list[Run]]:
    """(events, censored) inside the modulus range; curation-pending traces are skipped.

    A row whose notes mark it ``CENSORED`` must set ``include_in_scaling_fit`` to false.
    A blank cell defaults to true, and such a row would land in neither list, so it is refused.
    """
    lo, hi = modulus_range
    scoped = [r for r in runs if lo <= r.modulus <= hi]
    for r in scoped:
        if "censored" in r.notes.lower() and r.include_in_scaling_fit:
            raise ValueError(
                "A row marked CENSORED must set include_in_scaling_fit to false (a blank cell means "
                f"true): modulus={r.modulus}, weight_decay={r.weight_decay}, source={r.source!r}"
            )
    events = [r for r in fit_runs(scoped) if not _is_censored(r)]
    censored = [
        r
        for r in scoped
        if _is_censored(r)
        and r.max_epochs > 0
        and not r.include_in_scaling_fit
        and "trace" not in r.source.lower()
    ]
    return events, censored


@dataclass(frozen=True)
class AFTResult:
    design: Design
    param_names: list[str]
    params: dict[str, float]
    std_errors: dict[str, float]
    sigma: float
    log_likelihood: float
    n_events: int
    n_censored: int
    converged: bool


def _neg_log_likelihood(raw: Array, X: Array, offset: Array, log_t: Array, event: Array) -> float:
    k = X.shape[1]
    log_sigma = raw[k]
    z = (log_t - (offset + X @ raw[:k])) / np.exp(log_sigma)
    ll = np.sum(stats.norm.logpdf(z[event]) - log_sigma) if np.any(event) else 0.0
    if np.any(~event):
        ll += np.sum(stats.norm.logsf(z[~event]))
    return float(-ll)


def _numerical_hessian(fn: Callable[[Array], float], x: Array, h: float = 1e-4) -> Array:
    n = len(x)
    hess = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = h, h
            num = fn(x + ei + ej) - fn(x + ei - ej) - fn(x - ei + ej) + fn(x - ei - ej)
            hess[i, j] = hess[j, i] = num / (4 * h * h)
    return hess


def _std_errors(fn: Callable[[Array], float], raw: Array) -> Array:
    try:
        diag = np.diag(np.linalg.inv(_numerical_hessian(fn, raw)))
    except np.linalg.LinAlgError:
        return np.full(len(raw), np.nan)
    return np.sqrt(np.where(diag > 0, diag, np.nan))


def fit_aft(events: Sequence[Run], censored: Sequence[Run] = (), design: Design = "free") -> AFTResult:
    """Fit a log-normal AFT model; zero-variance covariates are pruned and reported as 0."""
    if len(events) < 3:
        raise ValueError("At least three observed (event) runs are required.")
    event_times = [r.grokking_epoch for r in events if r.grokking_epoch is not None]
    if len(event_times) != len(events):
        raise ValueError("Every event run needs a grokking_epoch.")
    columns, names, signs, p_power = DESIGNS[design]
    runs = [*events, *censored]
    p = np.array([r.modulus for r in runs], dtype=float)
    wd = np.array([r.weight_decay for r in runs], dtype=float)
    # The caller's split decides event vs censored. A censored run is the one-sided
    # observation tau > max_epochs, even when its grokking_epoch cell is populated.
    log_t = np.log([float(t) for t in event_times] + [float(r.max_epochs) for r in censored])
    event = np.array([True] * len(events) + [False] * len(censored), dtype=bool)
    offset = p_power * np.log(p)
    cols = columns(p, wd)
    keep = [0] + [j for j in range(1, len(cols)) if float(np.ptp(cols[j])) > 1e-12]
    X = np.column_stack([cols[j] for j in keep])

    theta0, *_ = np.linalg.lstsq(X[event], log_t[event] - offset[event], rcond=None)
    sigma0 = max(float(np.std(log_t[event] - offset[event] - X[event] @ theta0)), 1e-2)
    args = (X, offset, log_t, event)
    nm = optimize.minimize(
        _neg_log_likelihood,
        np.concatenate([theta0, [np.log(sigma0)]]),
        args=args,
        method="Nelder-Mead",
        options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10},
    )
    res = optimize.minimize(_neg_log_likelihood, nm.x, args=args, method="BFGS", options={"maxiter": 5000})
    std = _std_errors(lambda v: _neg_log_likelihood(v, *args), res.x)

    params = dict.fromkeys(names, 0.0)
    se = dict.fromkeys(names, float("nan"))
    for slot, j in enumerate(keep):
        params[names[j]] = float(signs[j] * res.x[slot])
        se[names[j]] = float(std[slot])
    return AFTResult(
        design=design,
        param_names=names,
        params=params,
        std_errors=se,
        sigma=float(np.exp(res.x[len(keep)])),
        log_likelihood=-float(res.fun),
        n_events=int(np.sum(event)),
        n_censored=int(np.sum(~event)),
        converged=bool(res.success) or float(res.fun) <= float(nm.fun) + 1e-6,
    )


@dataclass(frozen=True)
class CensoringReport:
    design: Design
    modulus_range: tuple[int, int]
    n_events: int
    censored: list[Run]
    excluding: AFTResult
    including: AFTResult


def censoring_impact_report(
    csv_path: Path = DEFAULT_RUN_TABLE,
    design: Design = "power_only",
    modulus_range: tuple[int, int] = (2, 80),
) -> CensoringReport:
    """Fit the transition-zone law with and without the censored run(s)."""
    events, censored = select_runs(load_default_dataset(csv_path), modulus_range)
    return CensoringReport(
        design=design,
        modulus_range=modulus_range,
        n_events=len(events),
        censored=censored,
        excluding=fit_aft(events, (), design),
        including=fit_aft(events, censored, design),
    )


def format_report(report: CensoringReport) -> str:
    rule = "=" * 78
    lines = [
        rule,
        " CENSORING-AWARE SCALING FIT (log-normal AFT / Tobit in log space)",
        rule,
        f" design={report.design}  modulus_range={report.modulus_range}  "
        f"events={report.n_events}  censored={len(report.censored)}",
        *(f"   censored: p={r.modulus}  (tau > {r.max_epochs})" for r in report.censored),
    ]
    for label, fit in [
        ("EXCLUDING censored (status quo)", report.excluding),
        ("INCLUDING censored (AFT)", report.including),
    ]:
        lines += ["-" * 78, f" {label}"]
        lines += [
            f"   {n:8s} = {fit.params[n]:8.3f}  (se {fit.std_errors[n]:.3f})" for n in fit.param_names
        ]
        lines.append(
            f"   sigma    = {fit.sigma:8.3f}   logL = {fit.log_likelihood:8.3f}   converged={fit.converged}"
        )
    lines.append(rule)
    return "\n".join(lines)


def main() -> None:
    print(format_report(censoring_impact_report()))


if __name__ == "__main__":
    main()
