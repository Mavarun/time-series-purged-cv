"""Slice 19: bootstrap marginal p-values and the BH / BY step-ups (checked against statsmodels)."""

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from purged_cv.bootstrap import bootstrap_marginal_pvalues, centred_draws, fdr_stepup, romano_wolf_stepdown


def test_marginal_pvalues():
    t = np.array([3.0, 0.0, -2.0])
    D = np.array([[1.0, 0.5, -3.0], [3.5, -0.5, -1.0], [0.0, 0.0, -2.5]])
    assert np.allclose(bootstrap_marginal_pvalues(t, D), [(1 + 1) / 4, (1 + 2) / 4, (1 + 1) / 4])


def test_best_marginal_p_is_at_most_the_stepdown_p():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((500, 10)) * 0.01
    M[:, 0] += 0.001
    t, D = centred_draws(M, n_boot=199, seed=4)
    p = bootstrap_marginal_pvalues(t, D)
    rw = romano_wolf_stepdown(M, n_boot=199, seed=4)
    assert np.all(p <= rw["p_adj"] + 1e-12)  # a marginal tail is inside the max tail


@pytest.mark.parametrize("method,sm", [("bh", "fdr_bh"), ("by", "fdr_by")])
@pytest.mark.parametrize("seed", range(20))
def test_matches_statsmodels(method, sm, seed):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.uniform(0, 0.01, rng.integers(0, 6)), rng.uniform(0, 1, 30)])
    rng.shuffle(p)
    assert np.array_equal(fdr_stepup(p, 0.05, method), multipletests(p, 0.05, method=sm)[0])


def test_step_up_not_step_down():
    # p_(1) > q/m but p_(2) <= 2q/m: the step-up rejects both
    assert fdr_stepup(np.array([0.04, 0.045, 0.9]), q=0.1).tolist() == [True, True, False]
    assert fdr_stepup(np.array([]), 0.05).tolist() == []


def test_by_is_no_larger_than_bh():
    rng = np.random.default_rng(9)
    for _ in range(50):
        p = rng.uniform(0, 0.2, 25)
        assert np.all(fdr_stepup(p, 0.05, "by") <= fdr_stepup(p, 0.05, "bh"))


def test_bad_inputs():
    with pytest.raises(ValueError):
        fdr_stepup(np.ones((2, 2)))
    with pytest.raises(ValueError):
        fdr_stepup(np.ones(3), q=0.0)
    with pytest.raises(ValueError):
        fdr_stepup(np.ones(3), method="holm")
