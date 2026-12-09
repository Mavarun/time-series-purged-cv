"""Slice 18's decision: SPA_c trimming is ON in run_selection_diagnostics, tied to the committed verdict."""

import json
from pathlib import Path

from purged_cv import selection
from purged_cv.selection import run_selection_diagnostics

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_spa.json").read_text())


def test_default_tied_to_the_verdict():
    assert selection.RW_SPA_TRIM is (A["call"]["spa_trim_in_diagnostics"] == "ON") is True


def test_seed1_edge_table_unchanged_and_superset():
    # slice 18's reading on the iid-t stepdown (slice 19 made studentised the default; see test_selection_studentize)
    on = run_selection_diagnostics(n=2520, phi=0.1, cost_bps=2.0, seed=1, studentize=False)
    off = run_selection_diagnostics(n=2520, phi=0.1, cost_bps=2.0, seed=1, spa_trim=False, studentize=False)
    assert on.rw_spa_trim and not off.rw_spa_trim and off.rw_n_trimmed == 0
    assert (off.rw_n_rejected, on.rw_n_rejected, on.rw_n_trimmed) == (5, 5, 9)  # README's seed-1 count holds
    assert set(off.rw_rejected_trials) <= set(on.rw_rejected_trials)
    assert all(d == 1 for _, d, _ in on.rw_rejected_trials)
    assert on.to_dict()["rw_spa_trim"] is True
    # nothing else in the diagnostics moves
    a, b = on.to_dict(), off.to_dict()
    for k in ("rw_spa_trim", "rw_n_trimmed", "rw_n_rejected", "rw_rejected_trials"):
        a.pop(k), b.pop(k)
    assert a == b


def test_null_seed1_still_names_nothing():
    d = run_selection_diagnostics(n=2520, phi=0.0, cost_bps=5.0, seed=1, studentize=False)
    assert d.rw_n_rejected == 0 and d.rw_n_trimmed == 7
