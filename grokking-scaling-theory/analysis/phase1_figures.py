"""Regenerate the phase-1 figures and print the log-exponent collapse report.

Writes, into ``--output-dir`` (default ``analysis/figures``):
log_exponent_collapse.png, modulus_scaling.png, algorithmic_family_comparison.png,
transition_zone_discovery.png.

    pip install -e . && python analysis/phase1_figures.py
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from grokking_scaling_theory.corrected_scaling_law import Run, fit_runs, load_default_dataset
from matplotlib import gridspec
from matplotlib.axes import Axes
from matplotlib.colors import Normalize

plt.switch_backend("Agg")

BETA = 0.65
LegendLoc = Literal["upper left", "upper right"]
Q_MARKS = [(0, "gray", ":"), (1, "orange", "--"), (2, "red", "-")]


def normalized_tau(r: Run, q: float) -> float:
    """tau * log(p)^q * wd^beta / p^2: constant across points if the law holds."""
    p, tau = r.modulus, r.grokking_epoch or 0
    return float(tau * (np.log(p) ** q) * (r.weight_decay**BETA) / (p**2))


def collapse(points: list[Run], q: float) -> tuple[float, float]:
    """(coefficient of variation, calibration constant C) at exponent q."""
    norm = [normalized_tau(r, q) for r in points]
    mean = np.mean(norm)
    return float(np.std(norm) / mean), float(mean)


def predictions(points: list[Run], q: float) -> list[float]:
    _, c = collapse(points, q)
    return [float(c * (r.modulus**2) / ((np.log(r.modulus) ** q) * (r.weight_decay**BETA))) for r in points]


def rel_errors(points: list[Run], q: float) -> list[float]:
    return [(pred - (r.grokking_epoch or 0)) / (r.grokking_epoch or 1) for r, pred in zip(points, predictions(points, q), strict=True)]


def print_report(points: list[Run], q_values: np.ndarray, cv_values: np.ndarray, q_best: float) -> None:
    rule = "=" * 80
    print(f"{rule}\n LOG-EXPONENT COLLAPSE ANALYSIS\n{rule}")
    print(f"\nDataset: {len(points)} points included in scaling fit\nFixed beta (weight decay exponent): {BETA}")
    print("\n" + "-" * 80 + "\n Q-VALUE SCAN\n" + "-" * 80)
    print(f"{'q':<8} {'CV':<12} {'Quality':<20}\n" + "-" * 40)
    for q in [0.0, 1.0, 1.5, 2.0, 2.5, 3.0]:
        print(f"{q:<8.1f} {collapse(points, q)[0]:<12.4f} {'*** BEST ***' if abs(q - q_best) < 0.1 else ''}")
    print("-" * 40 + f"\n\nOptimal q = {q_best:.2f} (CV = {cv_values.min():.4f})")
    print("\n" + "-" * 80 + f"\n PREDICTIONS AT q = {q_best:.1f}\n" + "-" * 80)
    _, c = collapse(points, q_best)
    print(f"\nCalibration constant C = {c:.2f}")
    print(f"\nScaling law: tau = {c:.1f} * p^2 / (log(p)^{q_best:.1f} * wd^{BETA})")
    print(f"\n{'p':<8} {'wd':<8} {'tau_obs':<12} {'tau_pred':<12} {'error':<10} {'source':<15}\n" + "-" * 70)
    errs = rel_errors(points, q_best)
    for r, e, pred in zip(points, errs, predictions(points, q_best), strict=True):
        print(
            f"{r.modulus:<8} {r.weight_decay:<8.2f} {r.grokking_epoch:<12} "
            f"{pred:<12.0f} {e * 100:>+8.1f}% {r.source:<15}"
        )
    print("-" * 70)
    print(f"Mean absolute error: {np.mean(np.abs(errs)) * 100:.1f}%")
    print(f"Max absolute error:  {np.max(np.abs(errs)) * 100:.1f}%")
    print("\n" + "-" * 80 + "\n HYPOTHESIS COMPARISON\n" + "-" * 80)
    print(f"\n{'q':<6} {'CV':<10} {'Mean Err':<12} {'Hypothesis':<40}\n" + "-" * 70)
    for q, law in [(0.0, "p^2 / wd^beta (no log correction)"), (1.0, "p^2 / (log(p) * wd^beta)"),
                   (1.5, "p^2 / (log(p)^1.5 * wd^beta)"), (2.0, "p^2 / (log(p)^2 * wd^beta)")]:
        mean_err = np.mean(np.abs(rel_errors(points, q))) * 100
        mark = " <-- BEST" if abs(q - q_best) < 0.25 else ""
        print(f"{q:<6.1f} {collapse(points, q)[0]:<10.4f} {mean_err:<12.1f}% tau ~ {law}{mark}")
    print(rule)


def collapse_figure(points: list[Run], q_values: np.ndarray, cv_values: np.ndarray, q_best: float, out: Path) -> None:
    fig = plt.figure(figsize=(14, 5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.3)
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(q_values, cv_values, "b-", linewidth=2)
    ax1.axvline(x=q_best, color="r", linestyle="--", linewidth=1.5, label=f"Optimal q = {q_best:.2f}")
    for q_mark in [0, 1, 1.5, 2]:
        idx = np.argmin(np.abs(q_values - q_mark))
        ax1.plot(q_mark, cv_values[idx], "ko", markersize=8)
        ax1.annotate(f"q={q_mark}", (q_mark, cv_values[idx]), textcoords="offset points", xytext=(5, 5), fontsize=9)
    _style(ax1, "Log exponent q", "Coefficient of Variation", "(a) Collapse Quality vs Log Exponent", "upper right")
    ax1.set_xlim(0, 3)

    ax2 = fig.add_subplot(gs[1])
    _, c = collapse(points, q_best)
    wd_values = sorted({r.weight_decay for r in points})
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(wd_values)))
    wd_color = {wd: colors[i] for i, wd in enumerate(wd_values)}
    for r in points:
        ax2.scatter(r.modulus, normalized_tau(r, q_best), c=[wd_color[r.weight_decay]], s=100, edgecolors="black", linewidth=1)
    ax2.axhline(y=c, color="r", linestyle="-", linewidth=2, label=f"C = {c:.1f}")
    ax2.axhline(y=c * 1.2, color="r", linestyle=":", alpha=0.5)
    ax2.axhline(y=c * 0.8, color="r", linestyle=":", alpha=0.5)
    ylabel = f"$\\tau \\cdot \\log(p)^{{{q_best:.1f}}} \\cdot wd^{{{BETA}}} / p^2$"
    _style(ax2, "Modulus p", ylabel, f"(b) Data Collapse at q = {q_best:.1f}", "upper right")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=Normalize(vmin=min(wd_values), vmax=max(wd_values)))
    sm.set_array([])
    plt.colorbar(sm, ax=ax2, shrink=0.8).set_label("Weight Decay", fontsize=10)

    ax3 = fig.add_subplot(gs[2])
    for r, e in zip(points, rel_errors(points, q_best), strict=True):
        ax3.scatter(r.modulus, e * 100, c=[wd_color[r.weight_decay]], s=100, edgecolors="black", linewidth=1)
    ax3.axhline(y=0, color="k", linestyle="-", linewidth=1)
    ax3.axhline(y=20, color="r", linestyle=":", alpha=0.5)
    ax3.axhline(y=-20, color="r", linestyle=":", alpha=0.5)
    _style(ax3, "Modulus p", "Relative Error (%)", "(c) Prediction Residuals", None)
    fig.suptitle(
        "Log-Exponent Discrimination: $\\tau = C \\cdot p^2 / (\\log p)^q \\cdot wd^{\\beta}$", fontsize=14, y=1.02
    )
    _save(out, 300)


def modulus_figure(points: list[Run], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    wd1 = [r for r in points if abs(r.weight_decay - 1.0) < 0.01]
    moduli = np.array([r.modulus for r in wd1])
    taus = np.array([r.grokking_epoch for r in wd1])
    p_fit = np.linspace(min(moduli) * 0.9, max(moduli) * 1.1, 100)
    ax1.scatter(moduli, taus, s=100, c="blue", edgecolors="black", linewidth=1)
    ax2.scatter(np.log(moduli), np.log(taus), s=100, c="blue", edgecolors="black", linewidth=1)
    log_p = np.log(p_fit)
    for q, color, style in Q_MARKS:
        _, c = collapse(wd1, q)
        ax1.plot(p_fit, c * (p_fit**2) / (np.log(p_fit) ** q), color=color, linestyle=style, linewidth=2,
                 label=f"q={q}: $\\tau \\sim p^2/\\log(p)^{q}$")
    for q, color, style in Q_MARKS:
        _, c = collapse(wd1, q)
        ax2.plot(log_p, np.log(c) + 2 * log_p - q * np.log(log_p), color=color, linestyle=style, linewidth=2, label=f"q={q}")
    _style(ax1, "Modulus p", "Grokking Time $\\tau$", "(a) Grokking Time vs Modulus (wd=1.0)", "upper left")
    _style(ax2, "$\\log(p)$", "$\\log(\\tau)$", "(b) Log-Log Scaling", "upper left")
    fig.suptitle("Modulus Scaling at Fixed Weight Decay", fontsize=14, y=1.02)
    _save(out, 300)


# rule-formation rate gamma_R(p) per algorithmic family; tau ~ C / (gamma_R * wd^beta)
FAMILIES: dict[str, Callable[[float], float]] = {
    "Fourier": lambda p: (np.log(p) ** 2) / (p**2),
    "Position Encoding": lambda p: 1.0 / (p**2),
    "Lookup Table": lambda p: 1.0 / (p**4),
}
FAMILY_STYLE = {"Fourier": ("-", 20), "Position Encoding": ("--", 20), "Lookup Table": (":", 0.001)}


def family_figure(out: Path) -> None:
    _, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    p_values = np.linspace(20, 150, 100)
    for name, gamma in FAMILIES.items():
        style, c = FAMILY_STYLE[name]
        gammas = [gamma(int(p)) for p in p_values]
        axes[0].semilogy(p_values, gammas, style, linewidth=2, label=name)
        axes[1].semilogy(p_values, [c / (g * (1.0**BETA)) for g in gammas], style, linewidth=2, label=name)
    for q, color in zip([0, 1, 2], ["blue", "orange", "red"], strict=True):
        scaling = [(p**2) / (np.log(p) ** q) for p in p_values]
        axes[2].plot(p_values, np.array(scaling) / scaling[0], color=color, linewidth=2, label=f"q = {q}")
    for ax, (ylabel, title) in zip(axes, [
        ("gamma_R(p)", "(a) Rule-Formation Rate by Family"),
        ("Grokking Time tau", "(b) Predicted Grokking Time by Family"),
        ("Relative Grokking Time", "(c) Effect of Log Exponent q"),
    ], strict=True):
        ax.set_xlabel("Modulus p", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.legend()
        ax.grid(True, alpha=0.3)
    _save(out, 200)


PUBLISHED = {59: 5000, 97: 10000, 113: 15000}
LOCAL_SWEEP = {37: 8870, 41: 9480, 43: 9220, 47: 5680, 53: 4020}
C_FOURIER = 23.9


def transition_figure(out: Path) -> None:
    _, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5))
    pub_p, pub_t = list(PUBLISHED), list(PUBLISHED.values())
    loc_p, loc_t = list(LOCAL_SWEEP), list(LOCAL_SWEEP.values())
    ax.scatter(pub_p, pub_t, c="blue", s=120, marker="o", label="Published (Fourier)", zorder=5, edgecolors="black")
    ax.scatter(loc_p, loc_t, c="orange", s=120, marker="s", label="Local Sweep (Transition)", zorder=5, edgecolors="black")
    ax.scatter([31], [20000], c="red", s=120, marker="x", label="Censored (p=31)", zorder=5, linewidths=3)
    ax.axvspan(20, 40, alpha=0.15, color="red", label="Lookup Basin")
    ax.axvspan(40, 60, alpha=0.15, color="yellow", label="Transition Zone")
    ax.axvspan(60, 130, alpha=0.15, color="green", label="Fourier Basin")
    p_fit = np.linspace(59, 120, 50)
    ax.plot(p_fit, C_FOURIER * (p_fit**2) / (np.log(p_fit) ** 2), "b--", linewidth=2, label="Fourier: tau ~ p^2/log(p)^2")
    p_trans = np.linspace(35, 55, 50)
    ax.plot(p_trans, LOCAL_SWEEP[53] * 53 / p_trans, "orange", linestyle=":", linewidth=2, label="Transition: tau ~ 1/p")
    _axes12(ax, "Grokking Time tau", "(a) Grokking Time vs Modulus: Three Regimes", "upper left", 9)
    ax.set_xlim(25, 125)
    ax.set_ylim(0, 22000)

    def norm(p: int, tau: int) -> float:
        return float(tau * (np.log(p) ** 2) / (p**2))

    bx.scatter(pub_p, [norm(*pt) for pt in PUBLISHED.items()], c="blue", s=120, marker="o", label="Published", zorder=5, edgecolors="black")
    bx.scatter(loc_p, [norm(*pt) for pt in LOCAL_SWEEP.items()], c="orange", s=120, marker="s", label="Local Sweep", zorder=5, edgecolors="black")
    bx.axhline(y=C_FOURIER, color="blue", linestyle="--", linewidth=2, label=f"Fourier C = {C_FOURIER}")
    bx.axvspan(40, 60, alpha=0.15, color="yellow")
    bx.axvspan(60, 130, alpha=0.15, color="green")
    _axes12(bx, "Normalized tau: tau * log(p)^2 / p^2", "(b) Fourier-Normalized Grokking Time", "upper right", 10)
    bx.set_xlim(30, 125)
    _save(out, 200)


def _style(ax: Axes, xlabel: str, ylabel: str, title: str, legend: LegendLoc | None) -> None:
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=12)
    if legend:
        ax.legend(loc=legend)
    ax.grid(True, alpha=0.3)


def _axes12(ax: Axes, ylabel: str, title: str, loc: LegendLoc, fontsize: int) -> None:
    ax.set_xlabel("Modulus p", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=12)
    ax.legend(loc=loc, fontsize=fontsize)
    ax.grid(True, alpha=0.3)


def _save(out: Path, dpi: int) -> None:
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Figure saved to: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "figures")
    out = parser.parse_args().output_dir
    points = fit_runs(load_default_dataset())
    q_values = np.linspace(0.0, 3.0, 61)
    cv_values = np.array([collapse(points, q)[0] for q in q_values])
    q_best = float(q_values[np.argmin(cv_values)])
    print_report(points, q_values, cv_values, q_best)
    collapse_figure(points, q_values, cv_values, q_best, out / "log_exponent_collapse.png")
    modulus_figure(points, out / "modulus_scaling.png")
    family_figure(out / "algorithmic_family_comparison.png")
    transition_figure(out / "transition_zone_discovery.png")


if __name__ == "__main__":
    main()
