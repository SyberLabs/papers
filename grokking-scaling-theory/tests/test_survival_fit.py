"""Censoring in the AFT fit: the event/censored split from select_runs decides each run's likelihood term."""

from __future__ import annotations

from dataclasses import replace

import pytest
from grokking_scaling_theory.corrected_scaling_law import Run
from grokking_scaling_theory.survival_fit import fit_aft, select_runs


def _run(
    modulus: int,
    grokking_epoch: int | None,
    *,
    include: bool = True,
    notes: str = "",
) -> Run:
    return Run(
        modulus=modulus,
        weight_decay=1.0,
        learning_rate=0.001,
        max_epochs=20000,
        grokking_epoch=grokking_epoch,
        include_in_scaling_fit=include,
        source="fixture",
        notes=notes,
        optimizer="adamw",
        architecture="mlp",
    )


EVENTS = [_run(37, 8870), _run(41, 9480), _run(43, 9220), _run(47, 5680), _run(53, 4020)]


def test_censored_row_with_a_populated_epoch_is_censored_at_its_budget() -> None:
    # A CENSORED note with a populated epoch that differs from the budget: the epoch must not be used.
    flagged = _run(31, 5000, include=False, notes="CENSORED: grokking_epoch=max_epochs; excluded from fit")
    events, censored = select_runs([*EVENTS, flagged], (2, 80))
    assert events == EVENTS
    assert censored == [flagged]

    fit = fit_aft(events, censored, "power_only")
    assert (fit.n_events, fit.n_censored) == (5, 1)

    # Same fit as the run with a blank epoch, which can only be censored at max_epochs.
    reference = fit_aft(events, [replace(flagged, grokking_epoch=None)], "power_only")
    assert (reference.n_events, reference.n_censored) == (5, 1)
    assert fit.log_likelihood == pytest.approx(reference.log_likelihood)
    assert fit.params == pytest.approx(reference.params)
    assert fit.sigma == pytest.approx(reference.sigma)


def test_censored_row_whose_epoch_equals_its_budget_is_not_an_event() -> None:
    # The committed p=31 row: grokking_epoch == max_epochs == 20000 and a CENSORED note.
    flagged = _run(31, 20000, include=False, notes="CENSORED: grokking_epoch=max_epochs; excluded from fit")
    events, censored = select_runs([*EVENTS, flagged], (2, 80))
    fit = fit_aft(events, censored, "power_only")
    assert (fit.n_events, fit.n_censored) == (5, 1)


def test_censored_row_left_in_the_fit_is_refused() -> None:
    # A CENSORED note with include_in_scaling_fit true, which is what a blank cell parses to.
    # select_runs would put it in neither list, so it must refuse the row instead.
    flagged = _run(31, 20000, include=True, notes="CENSORED: grokking_epoch=max_epochs")
    with pytest.raises(ValueError, match="CENSORED.*include_in_scaling_fit"):
        select_runs([*EVENTS, flagged], (2, 80))


def test_event_run_without_an_epoch_is_rejected() -> None:
    with pytest.raises(ValueError, match="grokking_epoch"):
        fit_aft([*EVENTS, _run(59, None)])
