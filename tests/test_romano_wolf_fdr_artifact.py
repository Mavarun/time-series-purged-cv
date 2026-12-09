"""Slice 19's committed artifact: the calls recompute, the reading holds, one seed reproduces."""

import json
from pathlib import Path

from purged_cv import romano_wolf_fdr as F
from purged_cv.romano_wolf_calibration import FWER_CAP

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_fdr.json").read_text())
CELLS = {(c["n"], c["returns"]): c for c in A["cells"]}


def test_shape_and_calls():
    assert A["n_seeds"] == 300 and A["seed_start"] == 13200 and len(CELLS) == 4
    assert A["expectation"] == F.EXPECTATION
    assert F.call(F.cells_for_call(CELLS)) == A["call"] == {
        "G1": True, "G2": True, "F1": True, "F2": False,
        "studentize_in_diagnostics": "ON", "bh_in_diagnostics": "OFF"}


def _ratio(c, key, arm):
    return c[key][arm]["mean_true"] / c[key]["trim"]["mean_true"]


def test_g_reading_expectation_was_wrong():
    f = [c[k]["stud"]["fwer"] for c in CELLS.values() for k in F.KEYS]
    assert len(f) == 16 and max(f) <= FWER_CAP and round(max(f), 3) == 0.057  # GARCH-t 1260 phi 0
    dec = [_ratio(c, k, "stud") for c in CELLS.values() for k in ("rho0.5", "rho0.9")]
    assert min(dec) >= F.STUD_GAIN and round(min(dec), 3) == 1.137 and round(max(dec), 3) == 1.424
    assert min(_ratio(c, "base", "stud") for c in CELLS.values()) > 1.1
    # the phi 0 cells are where studentising costs FWER: above trimmed-t in 3 of 4, by at most 4 seeds of 300
    d = [c["phi0"]["stud"]["fwer"] - c["phi0"]["trim"]["fwer"] for c in CELLS.values()]
    assert sum(x > 0 for x in d) == 3 and max(d) <= 4 / 300 + 1e-12


def test_f_reading():
    assert max(c[k]["bh"]["fdr"] for c in CELLS.values() for k in F.KEYS) <= F.FDR_CAP
    dec = sorted(round(_ratio(c, k, "bh"), 3) for c in CELLS.values() for k in ("rho0.5", "rho0.9"))
    assert sum(x >= F.BH_GAIN for x in dec) == 2 and dec[0] == 0.986
    # BH's gain is real only without decoys; its FWER reaches 0.047 with them (FDR, not FWER, is what it controls)
    assert min(_ratio(c, "base", "bh") for c in CELLS.values()) > 1.15
    assert round(max(c[k]["bh"]["fwer"] for c in CELLS.values() for k in ("rho0.5", "rho0.9")), 3) == 0.047
    # BY is far below the stepdown everywhere
    assert max(_ratio(c, k, "by") for c in CELLS.values() for k in ("base", "rho0.5", "rho0.9")) < 0.2


def test_one_seed_reproduces():
    c = CELLS[(1260, "garch")]
    s = c["phi0"]["stud"]["false_seeds"][0]
    r = F.one_seed(1260, "garch", s)
    assert r["phi0"]["stud"]["false"] > 0
    assert (s in c["phi0"]["trim"]["false_seeds"]) == (r["phi0"]["trim"]["false"] > 0)
