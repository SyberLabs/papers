"""Run-table loading: fit membership spellings and the trace fallback for event times."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from grokking_scaling_theory.corrected_scaling_law import (
    CANDIDATES,
    CorrectedScalingLaw,
    compare_models,
    fit_candidate,
    fit_runs,
    load_default_dataset,
)

COLUMNS = [
    "modulus",
    "weight_decay",
    "learning_rate",
    "max_epochs",
    "grokking_threshold",
    "grokking_epoch",
    "include_in_scaling_fit",
    "source",
    "notes",
    "trace_path",
]


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "modulus": "97",
        "weight_decay": "1.0",
        "learning_rate": "0.001",
        "max_epochs": "10000",
        "grokking_threshold": "95",
        "grokking_epoch": "5000",
        "include_in_scaling_fit": "True",
        "source": "fixture",
        "notes": "",
        "trace_path": "",
    }
    row.update(overrides)
    return row


def _write_table(path: Path, rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.mark.parametrize("spelling", ["False", "false", "0", "no", "NO", "n", " n "])
def test_explicit_false_spellings_stay_out_of_the_fit(tmp_path: Path, spelling: str) -> None:
    table = _write_table(tmp_path / "runs.csv", [_row(include_in_scaling_fit=spelling)])
    runs = load_default_dataset(table)
    assert runs[0].include_in_scaling_fit is False
    assert fit_runs(runs) == []


@pytest.mark.parametrize("spelling", ["True", "true", "1", "yes", "Y"])
def test_explicit_true_spellings_enter_the_fit(tmp_path: Path, spelling: str) -> None:
    table = _write_table(tmp_path / "runs.csv", [_row(include_in_scaling_fit=spelling)])
    runs = load_default_dataset(table)
    assert runs[0].include_in_scaling_fit is True
    assert fit_runs(runs) == runs


@pytest.mark.parametrize("spelling", ["maybe", "2", "excluded", " "])
def test_unknown_fit_membership_is_rejected(tmp_path: Path, spelling: str) -> None:
    table = _write_table(tmp_path / "runs.csv", [_row(include_in_scaling_fit=spelling)])
    with pytest.raises(ValueError, match="include_in_scaling_fit"):
        load_default_dataset(table)


def test_empty_fit_membership_cell_defaults_to_included(tmp_path: Path) -> None:
    table = _write_table(tmp_path / "runs.csv", [_row(include_in_scaling_fit="")])
    runs = load_default_dataset(table)
    assert runs[0].include_in_scaling_fit is True
    assert fit_runs(runs) == runs


def test_missing_fit_membership_column_defaults_to_included(tmp_path: Path) -> None:
    row = _row()
    del row["include_in_scaling_fit"]
    table = tmp_path / "runs.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[c for c in COLUMNS if c != "include_in_scaling_fit"])
        writer.writeheader()
        writer.writerow(row)
    runs = load_default_dataset(table)
    assert runs[0].include_in_scaling_fit is True
    assert fit_runs(runs) == runs


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("grokking_epoch", "0"),
        ("grokking_epoch", "-5"),
        ("modulus", "1"),
        ("modulus", "0"),
        ("modulus", "-7"),
        ("weight_decay", "0"),
        ("weight_decay", "-0.1"),
        ("weight_decay", "nan"),
    ],
)
def test_out_of_domain_values_are_rejected_before_fitting(tmp_path: Path, field: str, value: str) -> None:
    good = [_row(modulus=m, grokking_epoch=e) for m, e in [("59", "5000"), ("97", "10000"), ("113", "15000")]]
    bad = _row(**{field: value, "source": "bad_row"})
    runs = load_default_dataset(_write_table(tmp_path / "runs.csv", [*good, bad]))
    for name in CANDIDATES:
        with pytest.raises(ValueError, match=rf"{field}.*source='bad_row'"):
            fit_candidate(runs, name)
    with pytest.raises(ValueError, match=field):
        compare_models(runs)


def test_evaluate_refuses_a_dataset_with_no_eligible_runs(tmp_path: Path) -> None:
    # One excluded row and one unobserved row: nothing reaches fit_runs.
    rows = [_row(include_in_scaling_fit="False"), _row(grokking_epoch="")]
    runs = load_default_dataset(_write_table(tmp_path / "runs.csv", rows))
    assert fit_runs(runs) == []
    law = CorrectedScalingLaw(C=7.0)
    for dataset in (runs, []):
        with pytest.raises(ValueError, match="without observed runs"):
            law.evaluate(dataset)
        assert law.C == 7.0


def test_evaluate_refuses_an_epoch_of_zero_before_touching_c(tmp_path: Path) -> None:
    good = [_row(modulus=m, grokking_epoch=e) for m, e in [("59", "5000"), ("97", "10000"), ("113", "15000")]]
    bad = _row(grokking_epoch="0", source="bad_row")
    runs = load_default_dataset(_write_table(tmp_path / "runs.csv", [*good, bad]))
    law = CorrectedScalingLaw(C=7.0)
    with pytest.raises(ValueError, match=r"grokking_epoch.*source='bad_row'"):
        law.evaluate(runs)
    assert law.C == 7.0
    # Without the bad row the same law evaluates normally.
    assert len(law.evaluate(runs[:3])) == 3


def _write_trace(path: Path, points: list[tuple[int, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_acc", "val_acc"])
        for epoch, val_acc in points:
            writer.writerow([epoch, 100.0, val_acc])


def test_blank_event_cell_is_recovered_from_a_relative_trace(tmp_path: Path) -> None:
    # Out of order on purpose: the first crossing by epoch counts, not by file position.
    _write_trace(tmp_path / "traces" / "p97.csv", [(300, 99.0), (100, 40.0), (200, 91.0), (250, 96.0)])
    table = _write_table(
        tmp_path / "tables" / "runs.csv",
        [_row(grokking_epoch="", grokking_threshold="90", trace_path="../traces/p97.csv")],
    )
    runs = load_default_dataset(table)
    assert runs[0].grokking_epoch == 200
    assert fit_runs(runs) == runs


def test_threshold_defaults_to_95_when_the_cell_is_blank(tmp_path: Path) -> None:
    _write_trace(tmp_path / "p97.csv", [(100, 94.9), (200, 95.0)])
    table = _write_table(tmp_path / "runs.csv", [_row(grokking_epoch="", grokking_threshold="", trace_path="p97.csv")])
    assert load_default_dataset(table)[0].grokking_epoch == 200


def test_summary_cell_wins_over_the_trace(tmp_path: Path) -> None:
    _write_trace(tmp_path / "p97.csv", [(100, 99.0)])
    table = _write_table(tmp_path / "runs.csv", [_row(grokking_epoch="4321", trace_path="p97.csv")])
    assert load_default_dataset(table)[0].grokking_epoch == 4321


def test_missing_or_uncrossed_trace_leaves_the_run_unobserved(tmp_path: Path) -> None:
    _write_trace(tmp_path / "flat.csv", [(100, 50.0), (200, 60.0)])
    table = _write_table(
        tmp_path / "runs.csv",
        [
            _row(grokking_epoch="", trace_path="absent.csv"),
            _row(grokking_epoch="", trace_path="flat.csv"),
        ],
    )
    runs = load_default_dataset(table)
    assert [r.grokking_epoch for r in runs] == [None, None]
    assert fit_runs(runs) == []


def test_committed_run_table_still_loads() -> None:
    runs = load_default_dataset()
    assert runs
    assert fit_runs(runs)
