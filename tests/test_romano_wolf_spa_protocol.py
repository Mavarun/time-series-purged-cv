"""Slice 18's frozen protocol: fresh seeds, Hansen's threshold and the calls."""

import numpy as np
import pytest

from purged_cv import romano_wolf_partial as P17
from purged_cv import romano_wolf_spa as S
from purged_cv.romano_wolf_calibration import SEEDS as S15


def test_seeds_are_fresh():
    used = set(S15) | set(P17.SEEDS) | set(range(12300, 12600)) | set(range(13900, 13940))
    assert len(S.SEEDS) == 300 and not used & set(S.SEEDS)


def test_threshold_is_hansens():
    assert round(S.spa_threshold(1170), 2) == 1.98 and round(S.spa_threshold(2430), 2) == 2.03
    assert S.spa_threshold(10_000) == pytest.approx(np.sqrt(2 * np.log(np.log(10_000))))
    with pytest.raises(ValueError):
        S.spa_threshold(10)


def _cells(fwer=0.01, ratio=0.9):
    f = {(n, r, k): fwer for n in S.NS for r in S.RETURNS for k in ("rho0.5", "rho0.9", "base", "phi0")}
    p = {(n, r, rho): ratio for n in S.NS for r in S.RETURNS for rho in S.RHOS}
    return f, p


def test_call():
    assert S.call(*_cells()) == {"H1": True, "H2": True, "spa_trim_in_diagnostics": "ON"}
    f, p = _cells()
    f[(1260, "normal", "phi0")] = 0.07
    assert S.call(f, p)["spa_trim_in_diagnostics"] == "OFF"
    f, p = _cells(ratio=0.79)
    assert S.call(f, p) == {"H1": True, "H2": False, "spa_trim_in_diagnostics": "OFF"}
    f, p = _cells()
    f.popitem()
    assert S.call(f, p)["H1"] is False  # a missing cell never passes
