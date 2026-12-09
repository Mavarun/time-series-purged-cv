"""Slice 19's frozen protocol: fresh seeds, the bars and the two calls."""

from purged_cv import romano_wolf_fdr as F
from purged_cv import romano_wolf_spa as S18


def test_seeds_are_fresh():
    used = set(range(12000, 13200)) | set(range(13900, 13940))
    assert len(F.SEEDS) == 300 and not used & set(F.SEEDS) and not set(S18.SEEDS) & set(F.SEEDS)


def test_frozen_constants():
    assert (F.FDR_Q, F.FDR_CAP, F.STUD_GAIN, F.STUD_FLOOR, F.BH_GAIN, F.CELLS_NEEDED) == (0.05, 0.063, 1.05, 0.95, 1.10, 6)
    assert F.RHOS == S18.RHOS and F.KEYS == S18.KEYS


def _cells(stud=1.0, bh=1.0, fwer=0.01, fdr=0.01):
    out = {}
    for n in F.NS:
        for r in F.RETURNS:
            for k in F.KEYS:
                base = 0.0 if k == "phi0" else 1.0
                out[(n, r, k)] = {"trim": {"fwer": 0.01, "fdr": 0.01, "mean_true": base},
                                  "stud": {"fwer": fwer, "fdr": 0.01, "mean_true": base * stud},
                                  "bh": {"fwer": 0.02, "fdr": fdr, "mean_true": base * bh},
                                  "by": {"fwer": 0.0, "fdr": 0.0, "mean_true": base * 0.5}}
    return out


def test_calls():
    assert F.call(_cells()) == {"G1": True, "G2": False, "F1": True, "F2": False,
                                "studentize_in_diagnostics": "OFF", "bh_in_diagnostics": "OFF"}
    v = F.call(_cells(stud=1.06, bh=1.2))
    assert v["studentize_in_diagnostics"] == "ON" and v["bh_in_diagnostics"] == "ON"
    assert F.call(_cells(stud=1.06, fwer=0.07))["G1"] is False
    assert F.call(_cells(bh=1.2, fdr=0.064))["bh_in_diagnostics"] == "OFF"
    c = _cells(stud=1.06)
    c[(1260, "normal", "base")]["stud"]["mean_true"] = 0.9  # a phi 0.1 cell below the 0.95 floor
    assert F.call(c)["G2"] is False
    c = _cells(stud=1.06)
    c.pop((2520, "garch", "phi0"))
    assert F.call(c)["G1"] is False  # a missing cell never passes
