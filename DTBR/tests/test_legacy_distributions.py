"""Scenarios written for the earlier single ``DistributionConfig`` model may omit ``kind``.

That model defaulted ``kind`` to ``"uniform"``, so an empty distribution object, or one
with only ``low`` and ``high``, must still load as a uniform distribution, including as a
component of a mixture.
"""

from __future__ import annotations

import json
from pathlib import Path

from dtbr_mc.calibration import load_scenario
from dtbr_mc.config import Beta, Mixture, Normal, Uniform


def _write_scenario(tmp_path: Path, agents: dict[str, object]) -> str:
    path = tmp_path / "legacy_scenario.json"
    path.write_text(json.dumps({"name": "legacy", "agents": {"variables": agents}}), encoding="utf-8")
    return str(path)


def test_top_level_distribution_without_kind_loads_as_uniform(tmp_path: Path) -> None:
    scn = load_scenario(
        _write_scenario(
            tmp_path,
            {
                "curiosity": {},
                "risk_tolerance": {"low": 0.2, "high": 0.4},
                "interpretive_capacity": {"kind": "beta", "a": 2.0, "b": 5.0},
            },
        )
    )
    variables = scn.agents.variables
    assert isinstance(variables["curiosity"], Uniform)
    risk = variables["risk_tolerance"]
    assert isinstance(risk, Uniform)
    assert (risk.low, risk.high) == (0.2, 0.4)
    assert isinstance(variables["interpretive_capacity"], Beta)


def test_mixture_component_without_kind_loads_as_uniform(tmp_path: Path) -> None:
    scn = load_scenario(
        _write_scenario(
            tmp_path,
            {
                "curiosity": {
                    "kind": "mixture",
                    "components": [{"low": 0.1, "high": 0.3}, {}, {"kind": "normal", "mean": 0.7}],
                    "weights": [0.25, 0.25, 0.5],
                }
            },
        )
    )
    mixture = scn.agents.variables["curiosity"]
    assert isinstance(mixture, Mixture)
    first, second, third = mixture.components
    assert isinstance(first, Uniform)
    assert (first.low, first.high) == (0.1, 0.3)
    assert isinstance(second, Uniform)
    assert isinstance(third, Normal)
    assert third.mean == 0.7


def test_loaded_legacy_scenario_round_trips(tmp_path: Path) -> None:
    scn = load_scenario(_write_scenario(tmp_path, {"curiosity": {"low": 0.3, "high": 0.6}}))
    again = type(scn).model_validate_json(scn.model_dump_json())
    assert again == scn
    assert isinstance(again.agents.variables["curiosity"], Uniform)
