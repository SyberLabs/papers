"""Phase-1 run table, candidate scaling laws and their fit competition.

The preferred fixed-exponent law ``tau = C * p^2 / (log(p)^k * wd^beta)`` is
evaluated next to competing log-linear laws, never on its own.

    python -m grokking_scaling_theory.corrected_scaling_law
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_RUN_TABLE = Path(__file__).resolve().parents[2] / "data" / "empirical_scaling_runs.csv"
RULE = "=" * 90
Array = np.ndarray
Column = Callable[[Array, Array], Array]


@dataclass(frozen=True)
class Run:
    """One row of the run table. ``grokking_epoch is None`` means not observed."""

    modulus: int
    weight_decay: float
    learning_rate: float
    max_epochs: int
    grokking_epoch: int | None
    include_in_scaling_fit: bool
    source: str
    notes: str
    optimizer: str
    architecture: str


_TRUE = frozenset({"true", "1", "yes", "y"})
_FALSE = frozenset({"false", "0", "no", "n"})


def _parse_bool(value: str | None, column: str, default: bool) -> bool:
    """A missing column or empty cell gives ``default``; otherwise only the spellings above parse."""
    if value is None or value == "":
        return default
    normalized = value.strip().lower()
    if normalized in _TRUE:
        return True
    if normalized in _FALSE:
        return False
    raise ValueError(f"Could not parse boolean value for {column}: {value!r}")


def _trace_grokking_epoch(trace_file: Path, threshold: float) -> int | None:
    """First checkpoint epoch whose ``val_acc`` reaches ``threshold``, or None."""
    with trace_file.open(newline="", encoding="utf-8") as handle:
        checkpoints = [
            (int(float(row["epoch"])), float(row["val_acc"]))
            for row in csv.DictReader(handle)
            if (row.get("epoch") or "") and (row.get("val_acc") or "")
        ]
    for epoch, val_acc in sorted(checkpoints):
        if val_acc >= threshold:
            return epoch
    return None


def _grokking_epoch(row: dict[str, str], base_dir: Path) -> int | None:
    """The summary cell wins; when it is blank, a present trace supplies the first crossing."""
    epoch = row.get("grokking_epoch") or ""
    if epoch:
        return int(float(epoch))
    trace_path = row.get("trace_path") or ""
    if not trace_path:
        return None
    trace_file = Path(trace_path)
    if not trace_file.is_absolute():
        trace_file = (base_dir / trace_file).resolve()
    if not trace_file.is_file():
        # Traces are machine-local artifacts; a missing one leaves the summary row as is.
        return None
    threshold = float(row.get("grokking_threshold") or 95.0)
    return _trace_grokking_epoch(trace_file, threshold)


def _run(row: dict[str, str], base_dir: Path) -> Run:
    return Run(
        modulus=int(float(row["modulus"])),
        weight_decay=float(row["weight_decay"]),
        learning_rate=float(row["learning_rate"]),
        max_epochs=int(float(row["max_epochs"])),
        grokking_epoch=_grokking_epoch(row, base_dir),
        include_in_scaling_fit=_parse_bool(
            row.get("include_in_scaling_fit"), "include_in_scaling_fit", default=True
        ),
        source=row.get("source") or "run_table",
        notes=row.get("notes") or "",
        optimizer=row.get("optimizer") or "adamw",
        architecture=row.get("architecture") or "mlp",
    )


def load_default_dataset(csv_path: Path = DEFAULT_RUN_TABLE) -> list[Run]:
    """Load a run table; relative ``trace_path`` cells resolve against the table's directory."""
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return [_run(row, csv_path.parent) for row in csv.DictReader(handle)]


def fit_runs(runs: list[Run]) -> list[Run]:
    """Observed runs that are included in scaling-law fits."""
    return [r for r in runs if r.include_in_scaling_fit and r.grokking_epoch is not None]


def _loglog(p: Array) -> Array:
    return np.log(np.log(p))


# Each law is log(tau) = offset(p, wd) + c0 + sum_i c_i * column_i(p, wd).
CANDIDATES: dict[str, tuple[Column, list[Column]]] = {
    "power_law_p_only": (lambda p, wd: np.zeros_like(p), [lambda p, wd: np.log(p)]),
    "mean_field_p2_over_wd": (lambda p, wd: 2.0 * np.log(p) - np.log(wd), []),
    "p2_over_logp": (lambda p, wd: 2.0 * np.log(p) - _loglog(p) - np.log(wd), []),
    "p2_over_logp2": (lambda p, wd: 2.0 * np.log(p) - 2.0 * _loglog(p) - np.log(wd), []),
    "flexible_logk_wdbeta": (
        lambda p, wd: 2.0 * np.log(p),
        [lambda p, wd: -_loglog(p), lambda p, wd: -np.log(wd)],
    ),
}


@dataclass(frozen=True)
class FitResult:
    name: str
    coefficients: tuple[float, ...]
    in_sample_rmse_log: float
    loo_rmse_log: float
    max_abs_log_error: float


def _check_log_domains(runs: list[Run]) -> None:
    """The laws take log(tau), log(wd) and log(log(p)), so each argument must be positive."""
    for r in runs:
        checks: tuple[tuple[str, float | None, float], ...] = (
            ("grokking_epoch", r.grokking_epoch, 0),
            ("modulus", r.modulus, 1),
            ("weight_decay", r.weight_decay, 0),
        )
        for field, value, bound in checks:
            if value is None or not value > bound:
                raise ValueError(
                    f"{field} must be > {bound:g} for log-space fitting, got {value!r} in the row with "
                    f"modulus={r.modulus}, weight_decay={r.weight_decay}, grokking_epoch={r.grokking_epoch}, "
                    f"source={r.source!r}"
                )


def fit_candidate(runs: list[Run], name: str) -> FitResult:
    observed = fit_runs(runs)
    if len(observed) < 3:
        raise ValueError("At least three observed runs are required for fit competition.")
    _check_log_domains(observed)
    offset, columns = CANDIDATES[name]
    p = np.array([r.modulus for r in observed], dtype=float)
    wd = np.array([r.weight_decay for r in observed], dtype=float)
    tau = np.array([r.grokking_epoch for r in observed], dtype=float)
    X = np.column_stack([np.ones_like(p), *(col(p, wd) for col in columns)])
    y = np.log(tau) - offset(p, wd)
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = X @ coeffs - y
    loo = []
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        c, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
        loo.append(float(X[i] @ c) - y[i])
    return FitResult(
        name=name,
        coefficients=tuple(float(c) for c in coeffs),
        in_sample_rmse_log=float(np.sqrt(np.mean(residuals**2))),
        loo_rmse_log=float(np.sqrt(np.mean(np.square(loo)))),
        max_abs_log_error=float(np.max(np.abs(residuals))),
    )


def compare_models(runs: list[Run]) -> list[FitResult]:
    """Fit every candidate law and rank by leave-one-out error."""
    results = [fit_candidate(runs, name) for name in CANDIDATES]
    return sorted(results, key=lambda r: (r.loo_rmse_log, r.in_sample_rmse_log))


@dataclass(frozen=True)
class LawPoint:
    run: Run
    tau_predicted: float
    error_pct: float


@dataclass
class CorrectedScalingLaw:
    """tau = C * p^2 / (log(p)^k * wd^beta); ``evaluate`` refits C in log space."""

    k: float = 1.5
    beta: float = 0.65
    C: float = 1.0

    def predict(self, p: float, wd: float) -> float:
        return float(self.C * p**2 / (np.log(p) ** self.k * wd**self.beta))

    def evaluate(self, runs: list[Run]) -> list[LawPoint]:
        observed = fit_runs(runs)
        # Refuse before any log is taken or C is touched, so a refusal leaves C as it was.
        if not observed:
            raise ValueError("Cannot evaluate corrected scaling law without observed runs.")
        _check_log_domains(observed)
        taus = np.array([r.grokking_epoch for r in observed], dtype=float)
        self.C = 1.0
        log_c1 = np.array([np.log(self.predict(r.modulus, r.weight_decay)) for r in observed])
        self.C = float(np.exp(np.mean(np.log(taus) - log_c1)))
        preds = [self.predict(r.modulus, r.weight_decay) for r in observed]
        return [
            LawPoint(r, pred, abs(pred - tau) / tau * 100.0)
            for r, pred, tau in zip(observed, preds, taus, strict=True)
        ]


def _errors(points: list[LawPoint]) -> Array:
    return np.array([pt.error_pct for pt in points], dtype=float)


def _print_summary(runs: list[Run]) -> None:
    observed = [r for r in runs if r.grokking_epoch is not None]
    print(RULE + "\n STRUCTURED EMPIRICAL DATASET\n" + RULE)
    print(f"Runs:         {len(runs)}")
    print(f"Observed:     {len(observed)}")
    print(f"Censored:     {len(runs) - len(observed)}")
    print(f"Used in fit:  {len(fit_runs(runs))}")
    print(f"Moduli:       {sorted({r.modulus for r in runs})}")
    print(f"Weight decays:{sorted({r.weight_decay for r in runs})}")
    print(f"Optimizers:   {sorted({r.optimizer for r in runs})}")
    print(f"Architectures:{sorted({r.architecture for r in runs})}")
    print(RULE)


def _print_fit_competition(runs: list[Run]) -> None:
    print("\n" + RULE + "\n FIT COMPETITION\n" + RULE)
    print(f"{'Model':<24} {'LOO RMSE(log)':<16} {'In-sample RMSE(log)':<20} {'Max |log err|':<14}")
    print("-" * 90)
    for r in compare_models(runs):
        print(
            f"{r.name:<24} {r.loo_rmse_log:<16.4f} "
            f"{r.in_sample_rmse_log:<20.4f} {r.max_abs_log_error:<14.4f}"
        )
    print("-" * 90)


def _print_fixed_law(runs: list[Run]) -> None:
    print("\n" + RULE + "\n FIXED-EXPONENT CANDIDATE LAW\n" + RULE)
    print("tau = C * p^2 / (log(p)^k * wd^beta)")
    print("Current fixed exponents under test: k = 1.5, beta = 0.65")
    law = CorrectedScalingLaw()
    points = law.evaluate(runs)
    print("-" * 90 + f"\nFitted constant C = {law.C:.2f}\n" + "-" * 90)
    print(f"{'p':<8} {'wd':<8} {'tau_emp':<12} {'tau_pred':<12} {'error':<10} {'source':<15}")
    print("-" * 90)
    for pt in points:
        r = pt.run
        print(
            f"{r.modulus:<8} {r.weight_decay:<8} {float(r.grokking_epoch or 0):<12.0f} "
            f"{pt.tau_predicted:<12.0f} {pt.error_pct:<10.1f}% {r.source:<15}"
        )
    errors = _errors(points)
    print("-" * 90)
    print(f"Mean error: {np.mean(errors):.1f}%")
    print(f"Max error:  {np.max(errors):.1f}%")
    print(f"Std error:  {np.std(errors):.1f}%")
    print("-" * 90)


def _print_sensitivity(runs: list[Run]) -> None:
    print("\n" + RULE + "\n EXPONENT SENSITIVITY ANALYSIS\n" + RULE)
    print(f"{'k':<8} {'beta':<8} {'Mean Err':<12} {'Max Err':<12}")
    print("-" * 45)
    best = (float("inf"), 1.5, 0.65)
    for k in [1.0, 1.25, 1.5, 1.75, 2.0]:
        for beta in [0.5, 0.6, 0.65, 0.7, 0.8]:
            errors = _errors(CorrectedScalingLaw(k=k, beta=beta).evaluate(runs))
            mean = float(np.mean(errors))
            print(f"{k:<8} {beta:<8} {mean:<12.1f}% {np.max(errors):<12.1f}%")
            best = min(best, (mean, k, beta), key=lambda b: b[0])
    print("-" * 45)
    print(f"Best grid point: k = {best[1]}, beta = {best[2]}, mean error = {best[0]:.1f}%")


def _print_predictions(runs: list[Run]) -> None:
    law = CorrectedScalingLaw()
    law.evaluate(runs)
    print("\n" + RULE + "\n CANDIDATE PREDICTIONS\n" + RULE)
    print(f"Using fitted constant C = {law.C:.2f}")
    print("\nPredictions for wd=1.0:")
    for p in [17, 23, 37, 53, 67, 83, 127, 151]:
        print(f"  p={p:<4} -> tau ~ {law.predict(p, 1.0):.0f}")
    print("\nPredictions for p=97:")
    for wd in [2.0, 0.5, 0.2, 0.05, 0.005]:
        print(f"  wd={wd:<5} -> tau ~ {law.predict(97, wd):.0f}")


def main() -> None:
    runs = load_default_dataset()
    _print_summary(runs)
    _print_fit_competition(runs)
    _print_fixed_law(runs)
    _print_sensitivity(runs)
    _print_predictions(runs)


if __name__ == "__main__":
    main()
