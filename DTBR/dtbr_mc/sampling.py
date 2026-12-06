"""Seeded sampling of agent populations and per-agent environments on [0, 1]."""

from __future__ import annotations

from typing import assert_never

import numpy as np
import pandas as pd
from scipy import stats

from dtbr_mc.config import (
    AGENT_VARIABLE_NAMES,
    ENVIRONMENT_VARIABLE_NAMES,
    AgentConfig,
    Beta,
    Constant,
    Distribution,
    EnvironmentConfig,
    Mixture,
    Normal,
    Uniform,
)


def sample_distribution(cfg: Distribution, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` independent samples from ``cfg`` and clip to ``cfg.clip``."""
    match cfg:
        case Uniform():
            x = rng.uniform(cfg.low, cfg.high, size=n)
        case Normal():
            x = rng.normal(cfg.mean, cfg.std, size=n)
        case Beta():
            x = rng.beta(cfg.a, cfg.b, size=n)
        case Constant():
            x = np.full(n, cfg.value, dtype=float)
        case Mixture():
            w = np.asarray(cfg.weights, dtype=float) if cfg.weights else np.ones(len(cfg.components))
            idx = rng.choice(len(cfg.components), size=n, p=w / w.sum())
            x = np.empty(n, dtype=float)
            for k, comp in enumerate(cfg.components):
                mask = idx == k
                if mask.any():
                    x[mask] = sample_distribution(comp, int(mask.sum()), rng)
        case _:
            assert_never(cfg)
    return np.clip(x, *cfg.clip)


def quantile(cfg: Distribution, u: np.ndarray) -> np.ndarray:
    """Inverse CDF at ``u`` for copula transforms (mixtures are never correlated)."""
    match cfg:
        case Uniform():
            x = stats.uniform(loc=cfg.low, scale=max(cfg.high - cfg.low, 1e-12)).ppf(u)
        case Normal():
            x = stats.norm(loc=cfg.mean, scale=max(cfg.std, 1e-12)).ppf(u)
        case Beta():
            x = stats.beta(cfg.a, cfg.b).ppf(u)
        case Constant():
            x = np.full_like(u, cfg.value, dtype=float)
        case Mixture():
            raise ValueError("quantile not supported for mixtures")
        case _:
            assert_never(cfg)
    return np.asarray(np.clip(x, *cfg.clip), dtype=float)


def correlated_uniforms(corr: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Gaussian-copula U(0,1) draws with target correlation ``corr`` (made PSD first)."""
    vals, vecs = np.linalg.eigh(corr)
    psd = vecs @ np.diag(np.clip(vals, 1e-8, None)) @ vecs.T
    dinv = np.diag(1.0 / np.sqrt(np.diag(psd)))
    chol = np.linalg.cholesky(dinv @ psd @ dinv)
    return np.asarray(stats.norm.cdf(rng.standard_normal(size=(n, corr.shape[0])) @ chol.T))


def _apply_correlations(cfg: AgentConfig, cols: dict[str, np.ndarray], n: int, rng: np.random.Generator) -> None:
    names = {p.var_a for p in cfg.correlations} | {p.var_b for p in cfg.correlations}
    corr_vars = [v for v in sorted(names) if not isinstance(cfg.variables[v], Mixture)]
    if len(corr_vars) < 2:
        return
    idx = {v: i for i, v in enumerate(corr_vars)}
    R = np.eye(len(corr_vars))
    for p in cfg.correlations:
        if p.var_a in idx and p.var_b in idx:
            R[idx[p.var_a], idx[p.var_b]] = R[idx[p.var_b], idx[p.var_a]] = p.rho
    u = correlated_uniforms(R, n, rng)
    for v in corr_vars:
        cols[v] = quantile(cfg.variables[v], u[:, idx[v]])


def sample_agents(cfg: AgentConfig, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Marginals, then copula correlations, then the upper-tail explorer minority."""
    cols = {name: sample_distribution(cfg.variables[name], n, rng) for name in AGENT_VARIABLE_NAMES}
    if cfg.correlations:
        _apply_correlations(cfg, cols, n, rng)
    ex = cfg.explorer
    n_explorer = int(round(ex.fraction * n))
    is_explorer = np.zeros(n, dtype=bool)
    if n_explorer > 0:
        chosen = rng.choice(n, size=n_explorer, replace=False)
        is_explorer[chosen] = True
        for v in (v for v in ex.variables if v in cols):
            lo, hi = cfg.variables[v].clip
            cols[v][chosen] = rng.uniform(lo + ex.lower_quantile * (hi - lo), hi, size=n_explorer)
    df = pd.DataFrame(cols)[list(AGENT_VARIABLE_NAMES)]
    df["is_explorer"] = is_explorer
    return df


def sample_environment(
    cfg: EnvironmentConfig, n: int, rng: np.random.Generator, overrides: dict[str, float] | None = None
) -> pd.DataFrame:
    """Per-agent environment rows; ``overrides`` pins variables to a constant."""
    pinned = overrides or {}
    cols = {
        name: np.full(n, float(pinned[name])) if name in pinned else sample_distribution(cfg.variables[name], n, rng)
        for name in ENVIRONMENT_VARIABLE_NAMES
    }
    return pd.DataFrame(cols)[list(ENVIRONMENT_VARIABLE_NAMES)]
