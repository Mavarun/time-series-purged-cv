"""``romano_wolf_stepdown(spa_trim=True)``: Hansen SPA_c re-centring of clearly poor trials."""

import numpy as np
import pytest

from purged_cv.bootstrap import romano_wolf_stepdown
from purged_cv.romano_wolf_spa import spa_threshold


def _panel(seed=0, T=600):
    rng = np.random.default_rng(seed)
    good = rng.normal(0.12, 1.0, (T, 2))
    null = rng.normal(0.0, 1.0, (T, 6))
    poor = rng.normal(-0.25, 1.0, (T, 8))
    return np.hstack([good, null, poor])


def test_default_is_plain_and_reports_no_trim():
    M = _panel()
    a = romano_wolf_stepdown(M, n_boot=200, seed=3)
    b = romano_wolf_stepdown(M, n_boot=200, seed=3, spa_trim=False)
    assert np.array_equal(a["p_adj"], b["p_adj"]) and not a["trimmed"].any()


def test_trims_exactly_the_rules_below_hansens_threshold():
    M = _panel()
    r = romano_wolf_stepdown(M, n_boot=200, seed=3, spa_trim=True)
    assert np.array_equal(r["trimmed"], r["t"] < -spa_threshold(M.shape[0]))
    assert r["trimmed"][8:].all() and not r["trimmed"][:8].any()


def test_superset_of_plain_on_the_same_draws():
    for seed in range(5):
        M = _panel(seed)
        p = romano_wolf_stepdown(M, n_boot=300, seed=seed)
        s = romano_wolf_stepdown(M, n_boot=300, seed=seed, spa_trim=True)
        assert np.all(s["p_adj"] <= p["p_adj"] + 1e-12)
        assert np.all(s["rejected"] >= p["rejected"])


def test_no_poor_trial_means_identical_result():
    rng = np.random.default_rng(1)
    M = rng.normal(0.02, 1.0, (500, 10))
    p = romano_wolf_stepdown(M, n_boot=200, seed=1)
    s = romano_wolf_stepdown(M, n_boot=200, seed=1, spa_trim=True)
    assert not s["trimmed"].any() and np.array_equal(p["p_adj"], s["p_adj"])


def test_trimming_lowers_the_first_step_p_when_poor_rules_dominate_the_max():
    # many poor but high-variance rules widen the plain max; trimming them lowers the best rule's p
    rng = np.random.default_rng(7)
    T = 800
    M = np.hstack([rng.normal(0.09, 1.0, (T, 1)), rng.normal(-0.3, 1.0, (T, 30))])
    p = romano_wolf_stepdown(M, n_boot=400, seed=7)
    s = romano_wolf_stepdown(M, n_boot=400, seed=7, spa_trim=True)
    assert s["trimmed"][1:].all() and s["p_adj"][0] < p["p_adj"][0]


def test_short_sample_rejected():
    with pytest.raises(ValueError):
        romano_wolf_stepdown(np.ones((10, 2)) + np.arange(20).reshape(10, 2), n_boot=10, spa_trim=True)
