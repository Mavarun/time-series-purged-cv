"""Slice 19: the draws / stepdown split is exact, and the studentised stepdown behaves as stated."""

import numpy as np
import pytest

from purged_cv.bootstrap import (
    centred_draws, reality_check_pvalue, romano_wolf_stepdown, stepdown_from_draws, studentized,
)


def _M(seed=0, T=600, N=12):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((T, N)) * 0.01
    M[:, :3] += 0.0015  # three real edges
    M[:, 6:] *= 3.0  # different scales, so studentising matters
    return M


@pytest.mark.parametrize("spa", [False, True])
def test_split_is_identical_to_the_shipped_stepdown(spa):
    M = _M()
    rw = romano_wolf_stepdown(M, n_boot=199, seed=3, spa_trim=spa)
    t, D = centred_draws(M, n_boot=199, seed=3)
    again = stepdown_from_draws(t, D, M.shape[0], spa_trim=spa)
    for k in ("t", "p_adj", "rejected", "trimmed"):
        assert np.array_equal(rw[k], again[k]), k
    assert rw["p_adj"][np.argmax(rw["t"])] == reality_check_pvalue(M, n_boot=199, seed=3)


def test_studentized_scales():
    M = _M()
    t, D = centred_draws(M, n_boot=199, seed=1)
    ts, Ds, s = studentized(t, D)
    assert np.allclose(Ds.std(axis=0, ddof=1), 1.0) and np.allclose(ts * s, t)
    D0 = D.copy()
    D0[:, 0] = 0.0
    _, _, s0 = studentized(t, D0)
    assert s0[0] == 1.0  # a constant column keeps its statistic


def test_studentized_stepdown():
    M = _M()
    rw = romano_wolf_stepdown(M, n_boot=199, seed=2, studentize=True)
    t, D = centred_draws(M, n_boot=199, seed=2)
    ts, _, _ = studentized(t, D)
    assert np.allclose(rw["t"], ts)
    assert set(np.flatnonzero(rw["rejected"])) <= {0, 1, 2}
    both = romano_wolf_stepdown(M, n_boot=199, seed=2, studentize=True, spa_trim=True)
    assert np.all(both["rejected"] >= rw["rejected"])  # trimming on the studentised scale: superset
    assert np.array_equal(both["trimmed"], ts < -np.sqrt(2 * np.log(np.log(M.shape[0]))))


def test_bad_alpha():
    t, D = centred_draws(_M(), n_boot=19, seed=0)
    with pytest.raises(ValueError):
        stepdown_from_draws(t, D, 600, alpha=1.0)
