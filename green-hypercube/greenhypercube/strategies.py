"""Search strategies. Each proposes which untested species to test next.

Most are single-agent scoring rules (:class:`ScoreStrategy`): score every species,
test the best untested one, with epsilon exploration and random exploration until
the rule has signal. Social search runs several agents per round.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np

from .config import StrategyConfig
from .hypercube.manifold import Manifold
from .utils import RNG

if TYPE_CHECKING:  # avoid a runtime import cycle with the simulation package
    from .simulation.environment import Environment


def _unit(v: np.ndarray) -> np.ndarray:
    """Scale to max 1 (unchanged when the max is not positive)."""
    m = v.max()
    return v / m if m > 0 else v


def _salience(m: Manifold) -> np.ndarray:
    sal = m.sensory_salience.astype(np.float64)
    return sal / (sal.max() or 1.0)


class Strategy:
    n_agents: int = 1  # experiments consumed per round

    def __init__(self, manifold: Manifold, rng: RNG, **params: Any) -> None:
        self.m = manifold
        self.rng = rng
        self.params = params

    def reset(self) -> None:
        pass

    def propose_batch(self, env: Environment) -> list[int]:
        raise NotImplementedError

    def observe(self, idx: int, reward: float) -> None:
        pass


class ScoreStrategy(Strategy):
    """Tracks revealed rewards and hits (reward >= discovery threshold)."""

    def __init__(self, manifold: Manifold, rng: RNG, epsilon: float = 0.05, **params: Any) -> None:
        super().__init__(manifold, rng, **params)
        self.epsilon = epsilon
        self.reset()

    def reset(self) -> None:
        self.observed: dict[int, float] = {}
        self.hits: list[int] = []

    def observe(self, idx: int, reward: float) -> None:
        self.observed[idx] = reward
        if reward >= self.m.discovery_threshold:
            self.hits.append(idx)

    def score(self, env: Environment) -> np.ndarray:
        raise NotImplementedError

    def has_signal(self) -> bool:
        return True

    def propose_batch(self, env: Environment) -> list[int]:
        untested = env.untested_indices()
        if untested.size == 0:
            return []
        if (not self.has_signal()) or (self.rng.random() < self.epsilon):
            return [int(self.rng.choice(untested))]
        scores = self.score(env)
        masked = np.full(self.m.n, -np.inf, dtype=np.float64)
        masked[untested] = scores[untested]
        masked[untested] += self.rng.normal(0, 1e-6, size=untested.size)  # tie-break
        return [int(np.argmax(masked))]


class RandomSearch(ScoreStrategy):
    """Unstructured baseline: always explore uniformly."""

    def has_signal(self) -> bool:
        return False

    def score(self, env: Environment) -> np.ndarray:
        return np.zeros(self.m.n)


class PhylogeneticSearch(ScoreStrategy):
    """Score = max phylogenetic similarity to any known hit; random before the first hit."""

    def __init__(self, manifold: Manifold, rng: RNG, scale: float | None = None, **params: Any) -> None:
        super().__init__(manifold, rng, **params)
        self.sim = manifold.phylo_similarity(scale=scale)

    def has_signal(self) -> bool:
        return len(self.hits) > 0

    def score(self, env: Environment) -> np.ndarray:
        return self.sim[:, np.array(self.hits, dtype=int)].max(axis=1)


class SensorySearch(ScoreStrategy):
    """Fixed chemistry-derived salience prior (bitter, aromatic, pungent)."""

    def __init__(self, manifold: Manifold, rng: RNG, **params: Any) -> None:
        super().__init__(manifold, rng, **params)
        sal = manifold.sensory_salience.astype(np.float64)
        self._score = sal / (sal.max() if sal.max() > 0 else 1.0)

    def score(self, env: Environment) -> np.ndarray:
        return self._score


class EcologicalSearch(ScoreStrategy):
    """Summed co-occurrence + animal-association strength to known hits, plus a light sensory prior."""

    def __init__(
        self,
        manifold: Manifold,
        rng: RNG,
        eco_weight: float = 1.0,
        bio_weight: float = 1.0,
        sensory_prior: float = 0.25,
        **params: Any,
    ) -> None:
        super().__init__(manifold, rng, **params)
        self.A = eco_weight * manifold.eco_adj + bio_weight * manifold.bio_adj
        self.prior = sensory_prior * _salience(manifold)

    def score(self, env: Environment) -> np.ndarray:
        s = self.prior.copy()
        if self.hits:
            s = s + self.A[:, np.array(self.hits, dtype=int)].sum(axis=1)
        return s


class DegreeRandomSearch(ScoreStrategy):
    """M2 rung 4: prefer well-connected species (graph degree), no reward-linked propagation."""

    def __init__(self, manifold: Manifold, rng: RNG, **params: Any) -> None:
        super().__init__(manifold, rng, **params)
        eco_d = np.fromiter((manifold.eco.degree(i) for i in range(manifold.n)), dtype=np.float64)
        bio_d = np.fromiter((manifold.bio.degree(i) for i in range(manifold.n)), dtype=np.float64)
        self.weights = eco_d + bio_d + 1.0

    def score(self, env: Environment) -> np.ndarray:
        return self.weights.copy()


class CulturalSearch(ScoreStrategy):
    """Phylo, sensory and ecological cues combined with weights learned online
    by multiplicative weights (cues that pointed at real hits gain influence)."""

    def __init__(
        self,
        manifold: Manifold,
        rng: RNG,
        learning_rate: float = 0.5,
        phylo_scale: float | None = None,
        **params: Any,
    ) -> None:
        super().__init__(manifold, rng, **params)
        self.lr = learning_rate
        self.sim = manifold.phylo_similarity(scale=phylo_scale)
        self.A = manifold.eco_adj + manifold.bio_adj
        self._sensory = _salience(manifold)
        self.weights = np.ones(3, dtype=np.float64)  # phylo, sensory, ecological

    def _cue_scores(self) -> np.ndarray:
        n = self.m.n
        phylo, eco = np.zeros(n), np.zeros(n)
        if self.hits:
            hit_idx = np.array(self.hits, dtype=int)
            phylo = self.sim[:, hit_idx].max(axis=1)
            eco = self.A[:, hit_idx].sum(axis=1)
        return np.column_stack([_unit(phylo), self._sensory, _unit(eco)]).astype(np.float64)

    def score(self, env: Environment) -> np.ndarray:
        return self._cue_scores() @ (self.weights / self.weights.sum())

    def observe(self, idx: int, reward: float) -> None:
        cue_vals = self._cue_scores()[idx]  # credit cues before the hit set changes
        super().observe(idx, reward)
        self.weights *= np.exp(self.lr * (reward - self.m.discovery_threshold) * cue_vals)
        self.weights = np.clip(self.weights, 1e-3, 1e3)


class SocialSearch(Strategy):
    """Agents on a social network share hits; each scores by association to hits it has heard of."""

    def __init__(
        self,
        manifold: Manifold,
        rng: RNG,
        n_agents: int = 8,
        topology: str = "watts_strogatz",
        transmission_prob: float = 0.4,
        epsilon: float = 0.1,
        phylo_weight: float = 0.5,
        sensory_prior: float = 0.25,
        ws_k: int = 4,
        ws_p: float = 0.2,
        **params: Any,
    ) -> None:
        super().__init__(manifold, rng, **params)
        self.n_agents = int(n_agents)
        self.transmission_prob = transmission_prob
        self.epsilon = epsilon
        self.phylo_weight = phylo_weight
        self.A = manifold.eco_adj + manifold.bio_adj
        self.sim = manifold.phylo_similarity()
        self.prior = sensory_prior * _salience(manifold)
        self.network = self._build_network(topology, ws_k, ws_p)
        self.reset()

    def _build_network(self, topology: str, k: int, p: float) -> nx.Graph:
        seed = int(self.rng.integers(0, 2**31 - 1))
        n = self.n_agents
        fixed = {"complete": nx.complete_graph, "ring": nx.cycle_graph, "star": lambda n: nx.star_graph(n - 1)}
        if topology in fixed:
            return fixed[topology](n)
        k = min(max(2, k), n - 1)
        k = max(2, k - (k % 2))
        return nx.watts_strogatz_graph(n, k, p, seed=seed)

    def reset(self) -> None:
        self.known: list[set[int]] = [set() for _ in range(self.n_agents)]
        self._pending: list[set[int]] = [set() for _ in range(self.n_agents)]  # delivered next round
        self._agent_of_idx: dict[int, int] = {}

    def _agent_score(self, agent: int) -> np.ndarray:
        s = self.prior.copy()
        if self.known[agent]:
            hit_idx = np.array(sorted(self.known[agent]), dtype=int)
            s = s + self.A[:, hit_idx].sum(axis=1)
            s = s + self.phylo_weight * self.sim[:, hit_idx].max(axis=1)
        return s

    def propose_batch(self, env: Environment) -> list[int]:
        for a in range(self.n_agents):
            self.known[a] |= self._pending[a]
            self._pending[a].clear()
        if env.untested_indices().size == 0:
            return []
        chosen: list[int] = []
        avail = np.ones(self.m.n, dtype=bool)
        avail[env.tested] = False
        for a in range(min(self.n_agents, int(avail.sum()))):
            cand = np.flatnonzero(avail)
            if self.rng.random() < self.epsilon:
                pick = int(self.rng.choice(cand))
            else:
                masked = np.full(self.m.n, -np.inf)
                masked[cand] = self._agent_score(a)[cand] + self.rng.normal(0, 1e-6, size=cand.size)
                pick = int(np.argmax(masked))
            chosen.append(pick)
            avail[pick] = False
            self._agent_of_idx[pick] = a
        return chosen

    def observe(self, idx: int, reward: float) -> None:
        agent = self._agent_of_idx.get(idx, 0)
        if reward >= self.m.discovery_threshold:
            self.known[agent].add(idx)
            for nb in self.network.neighbors(agent):
                if self.rng.random() < self.transmission_prob:
                    self._pending[nb].add(idx)


STRATEGY_KINDS: dict[str, type[Strategy]] = {
    "random": RandomSearch,
    "phylogenetic": PhylogeneticSearch,
    "sensory": SensorySearch,
    "ecological": EcologicalSearch,
    "degree_random": DegreeRandomSearch,
    "social": SocialSearch,
    "cultural": CulturalSearch,
}


def build_strategy(spec: StrategyConfig, manifold: Manifold, rng: RNG) -> Strategy:
    if spec.kind not in STRATEGY_KINDS:
        raise ValueError(f"unknown strategy kind {spec.kind!r}; choose from {sorted(STRATEGY_KINDS)}")
    return STRATEGY_KINDS[spec.kind](manifold, rng, **spec.params)
