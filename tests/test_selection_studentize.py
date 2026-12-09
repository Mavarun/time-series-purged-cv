"""Slice 19's decision: the studentised stepdown is ON in run_selection_diagnostics, tied to the committed verdict."""

import json
from pathlib import Path

from purged_cv import selection
from purged_cv.selection import run_selection_diagnostics

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_fdr.json").read_text())


def test_default_tied_to_the_verdict():
    assert selection.RW_STUDENTIZE is (A["call"]["studentize_in_diagnostics"] == "ON") is True
    assert A["call"]["bh_in_diagnostics"] == "OFF"
    assert not hasattr(selection.SelectionDiagnostics, "bh_selected")


def test_seed1_edge_table():
    on = run_selection_diagnostics(n=2520, phi=0.1, cost_bps=2.0, seed=1)
    off = run_selection_diagnostics(n=2520, phi=0.1, cost_bps=2.0, seed=1, studentize=False)
    assert on.rw_studentize and not off.rw_studentize and on.rw_spa_trim and off.rw_spa_trim
    assert (off.rw_n_rejected, on.rw_n_rejected, off.rw_n_trimmed, on.rw_n_trimmed) == (5, 5, 9, 10)
    assert set(on.rw_rejected_trials) == set(off.rw_rejected_trials)  # README's seed-1 rules do not move
    assert on.to_dict()["rw_studentize"] is True
    a, b = on.to_dict(), off.to_dict()
    for k in ("rw_studentize", "rw_n_trimmed", "rw_n_rejected", "rw_rejected_trials"):
        a.pop(k), b.pop(k)
    assert a == b  # nothing outside the stepdown moves


def test_null_seed1_still_names_nothing():
    d = run_selection_diagnostics(n=2520, phi=0.0, cost_bps=5.0, seed=1)
    assert d.rw_n_rejected == 0 and d.rw_n_trimmed == 7 and d.rw_studentize
