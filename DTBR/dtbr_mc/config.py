"""Pydantic configuration for DTBR-MC. Defaults reproduce the baseline specification."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Field, Tag, model_validator


class _Dist(BaseModel):
    clip: tuple[float, float] = (0.0, 1.0)


class Uniform(_Dist):
    kind: Literal["uniform"] = "uniform"
    low: float = 0.0
    high: float = 1.0


class Normal(_Dist):
    kind: Literal["normal"] = "normal"
    mean: float = 0.5
    std: float = 0.15


class Beta(_Dist):
    kind: Literal["beta"] = "beta"
    a: float = 2.0
    b: float = 2.0


class Constant(_Dist):
    kind: Literal["constant"] = "constant"
    value: float = 0.5


class Mixture(_Dist):
    kind: Literal["mixture"] = "mixture"
    components: list[Distribution] = Field(min_length=1)
    weights: list[float] | None = None

    @model_validator(mode="after")
    def _check_weights(self) -> Mixture:
        if self.weights is not None and len(self.weights) != len(self.components):
            raise ValueError("`weights` length must match `components`")
        return self


def _distribution_kind(value: Any) -> str | None:
    # Scenarios written for the earlier single DistributionConfig model may omit `kind`;
    # it defaulted to "uniform" there, so an object without one still loads as Uniform.
    if isinstance(value, dict):
        kind = value.get("kind", "uniform")
        return kind if isinstance(kind, str) else None
    kind = getattr(value, "kind", None)
    return kind if isinstance(kind, str) else None


# A univariate distribution on (a clipped subset of) the unit interval.
Distribution = Annotated[
    Annotated[Uniform, Tag("uniform")]
    | Annotated[Normal, Tag("normal")]
    | Annotated[Beta, Tag("beta")]
    | Annotated[Constant, Tag("constant")]
    | Annotated[Mixture, Tag("mixture")],
    Discriminator(_distribution_kind),
]
Mixture.model_rebuild()

AGENT_VARIABLE_NAMES: tuple[str, ...] = (
    "curiosity",
    "risk_tolerance",
    "technical_capability",
    "interpretive_capacity",
    "institutional_strength",
    "prestige_sensitivity",
    "economic_pressure",
    "ritualization_tendency",
    # v0.2 (H3): disposition to extract value (the warning-compliance vs grave-robbing moderator).
    "acquisitiveness",
)

ENVIRONMENT_VARIABLE_NAMES: tuple[str, ...] = (
    "visibility",
    "accessibility",
    "resource_attractiveness",
    "marker_clarity",
    "phenomenological_caution",
    "artificial_intentionality",
    "prestige_risk",
    "historical_memory",
    "repository_severity",
    # v0.2 (H3): the designable certainty lever, and the hazard's cap on achievable
    # perceived certainty (low for a latent radiological harm).
    "signal_certainty",
    "referent_certainty_ceiling",
)

# Outcome states that constitute physical disturbance of the repository.
DISTURBANCE_STATES: tuple[str, ...] = ("INVESTIGATE", "EXCAVATE")


class CorrelationPair(BaseModel):
    """Target Pearson correlation between two agent variables (Gaussian copula)."""

    var_a: str
    var_b: str
    rho: float = Field(..., ge=-0.999, le=0.999)


class ExplorerConfig(BaseModel):
    """Upper-tail minority: traits redrawn uniformly from [lower_quantile, 1]."""

    fraction: float = Field(0.05, ge=0.0, le=1.0)
    variables: list[str] = Field(
        default_factory=lambda: [
            "curiosity",
            "risk_tolerance",
            "technical_capability",
            "prestige_sensitivity",
            "acquisitiveness",  # v0.2: explorers are the risk-seeking offender subpopulation
        ]
    )
    lower_quantile: float = Field(0.8, ge=0.0, le=1.0)


def _fill(variables: dict[str, Distribution], names: tuple[str, ...], what: str) -> None:
    for name in names:
        variables.setdefault(name, Uniform())
    unknown = set(variables) - set(names)
    if unknown:
        raise ValueError(f"unknown {what} variables: {sorted(unknown)}")


class AgentConfig(BaseModel):
    variables: dict[str, Distribution] = Field(default_factory=dict)
    explorer: ExplorerConfig = Field(default_factory=ExplorerConfig)
    correlations: list[CorrelationPair] = Field(default_factory=list)

    @model_validator(mode="after")
    def _fill_defaults(self) -> AgentConfig:
        _fill(self.variables, AGENT_VARIABLE_NAMES, "agent")
        return self


class EnvironmentConfig(BaseModel):
    variables: dict[str, Distribution] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _fill_defaults(self) -> EnvironmentConfig:
        _fill(self.variables, ENVIRONMENT_VARIABLE_NAMES, "environment")
        return self


class BehaviorWeights(BaseModel):
    """Replaceable coefficients for the equations in ``behavior.py``.

    Funnel parameters (v0.2) are pre-registered in SPEC_H3.md; a BOUND note marks a
    parameter whose only license is a bounded or contested effect.
    """

    # Encounter
    enc_visibility: float = 0.5
    enc_accessibility: float = 0.5
    # Comprehension
    comp_interpretive_capacity: float = 0.7
    comp_marker_clarity: float = 0.3
    # Curiosity (drive toward the object)
    cur_curiosity: float = 0.4
    cur_prestige_risk: float = 0.3
    cur_artificial_intentionality: float = 0.2
    cur_ritualization_tendency: float = 0.1
    # Caution (brake)
    caut_phenomenological_caution: float = 0.5
    caut_comprehension: float = 0.3
    caut_institutional_strength: float = 0.2
    # Intervention drive
    int_curiosity: float = 0.5
    int_economic_pressure: float = 0.3
    int_technical_capability: float = 0.2
    # "backfire" model: prestige inversion strength (0 reduces to baseline)
    backfire_strength: float = 0.6

    # Funnel: notice stage (~88% notice baseline)
    notice_base: float = 0.88
    notice_conspicuity: float = 0.10
    notice_load: float = 0.10
    # Funnel: perceived value channels
    gamma_value_signaling: float = 0.5  # defense -> inferred worth. BOUND: [0, 1.0]
    delta_info_reward: float = 0.4
    rho_reactance: float = 0.3
    # Funnel: perceived deterrence (certainty, not severity)
    cert_base: float = 0.1
    kappa_signal_certainty: float = 0.8
    w_deterrence: float = 1.0
    # Amendment 1 (exploratory): comprehended dread is an affective brake.
    dread_weight: float = 0.4
    # Funnel: intent stage (Becker EU -> link)
    intent_gain: float = 6.0
    intent_threshold: float = 0.25
    intent_risk_shift: float = 0.25
    cost_weight: float = 0.2
    # Funnel: act stage. alpha BOUND small (field curiosity ~null); lambda is an
    # ASSUMPTION in magnitude: sweep, never point-estimate.
    alpha_attenuation: float = 0.2
    lambda_coupling: float = 0.0
    # defense_level composite weights
    defense_pc: float = 0.4
    defense_artificial: float = 0.3
    defense_prestige_risk: float = 0.3
    # Identifiability axes (SPEC_H3 section 7). The funnel models pin intent_form.
    intent_form: Literal["logistic", "piecewise"] = "logistic"
    deterrence_form: Literal["product", "certainty_gated"] = "product"
    cap_base: float = 0.6  # certainty_gated: share of deterrence independent of severity


class OutcomeThresholds(BaseModel):
    """Left-closed cut points: AVOID, OBSERVE, PRESERVE, INVESTIGATE, EXCAVATE."""

    avoid: float = 0.25
    observe: float = 0.45
    preserve: float = 0.65
    investigate: float = 0.85

    @model_validator(mode="after")
    def _monotone(self) -> OutcomeThresholds:
        cuts = [self.avoid, self.observe, self.preserve, self.investigate]
        if any(b <= a for a, b in zip(cuts, cuts[1:], strict=False)):
            raise ValueError("outcome thresholds must be strictly increasing")
        return self

    @property
    def edges(self) -> list[float]:
        return [0.0, self.avoid, self.observe, self.preserve, self.investigate, 1.0 + 1e-9]

    @property
    def labels(self) -> list[str]:
        return ["AVOID", "OBSERVE", "PRESERVE", "INVESTIGATE", "EXCAVATE"]


class SimulationConfig(BaseModel):
    n_agents: int = Field(100_000, ge=1)
    seed: int = 0
    model: str = "baseline"
    weights: BehaviorWeights = Field(default_factory=BehaviorWeights)
    agents: AgentConfig = Field(default_factory=AgentConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    thresholds: OutcomeThresholds = Field(default_factory=OutcomeThresholds)


class SweepSpec(BaseModel):
    variable: str
    start: float = 0.0
    stop: float = 1.0
    num: int = Field(25, ge=2)


class ExperimentConfig(BaseModel):
    """Experiment 001: each swept variable becomes a population-level control
    under common random numbers; ``weights`` overrides the model defaults."""

    name: str = "experiment_001"
    n_agents: int = Field(100_000, ge=1)
    seed: int = 0
    model: str = "baseline"
    sweeps: list[SweepSpec] = Field(
        default_factory=lambda: [
            SweepSpec(variable="marker_clarity", num=25),
            SweepSpec(variable="phenomenological_caution", num=25),
            SweepSpec(variable="interpretive_capacity", num=25),
        ]
    )
    ic_levels: list[float] = Field(default_factory=lambda: [0.15, 0.5, 0.85])
    bootstrap_n: int = Field(1000, ge=0)
    bootstrap_ci: float = Field(0.95, gt=0.0, lt=1.0)
    weights: BehaviorWeights | None = None
    output_dir: str = "outputs"
