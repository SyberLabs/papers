"""Scenario loading. Nothing is calibrated automatically.

A :class:`Scenario` bundles agent and environment priors, a behaviour model and
provenance notes as plain JSON. The files under ``examples/`` are stipulations,
not fits.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from dtbr_mc.config import AgentConfig, BehaviorWeights, EnvironmentConfig, SimulationConfig


class Scenario(BaseModel):
    name: str
    description: str = ""
    notes: str = ""
    calibrated: bool = Field(default=False, description="MUST stay False unless the priors were fitted to real data.")
    agents: AgentConfig = Field(default_factory=AgentConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    model: str = "baseline"
    weights: BehaviorWeights | None = None

    def to_simulation_config(self, n_agents: int = 100_000, seed: int = 0) -> SimulationConfig:
        return SimulationConfig(
            n_agents=n_agents,
            seed=seed,
            model=self.model,
            agents=self.agents,
            environment=self.environment,
            weights=self.weights or BehaviorWeights(),
        )


def load_scenario(path: str) -> Scenario:
    with open(path) as fh:
        return Scenario.model_validate_json(fh.read())
