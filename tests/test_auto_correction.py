"""The blended auto correction and the jackknife correction."""

import numpy as np
import pytest

import pymutualinfo.mutual_information as mi
from pymutualinfo.mutual_information import _entropy_jackknife, _mi_discrete


def test_auto_blends_between_miller_madow_and_permutation_mean():
    rng = np.random.default_rng(8)
    # Just above 3 rows per occupied cell: inside the ramp, with a small
    # Miller-Madow weight, so all 10 permutations are used.
    x, y = rng.integers(0, 8, 205), rng.integers(0, 8, 205)
    assert 3 < 205 / len(np.unique(x * 8 + y)) < 3.6
    auto = _mi_discrete(x, y, correction="auto")
    mm = _mi_discrete(x, y, correction="miller_madow")
    sm = _mi_discrete(x, y, correction="shuffle_mean")
    assert min(mm, sm) < auto < max(mm, sm)
    # At or above 8 rows per occupied cell: exactly Miller-Madow.
    x, y = rng.integers(0, 4, 2_000), rng.integers(0, 4, 2_000)
    assert _mi_discrete(x, y, correction="auto") == _mi_discrete(x, y, correction="miller_madow")
    # At or below 3: exactly the mean of 10 permutations.
    x, y = rng.integers(0, 30, 300), rng.integers(0, 30, 300)
    assert _mi_discrete(x, y, correction="auto") == _mi_discrete(x, y, correction="shuffle_mean")


@pytest.mark.parametrize("rule", ["occupied:5", "cells:5", "blend:2:6"])
def test_auto_rule_is_configurable(monkeypatch, rule):
    monkeypatch.setattr(mi, "AUTO_RULE", rule)
    rng = np.random.default_rng(10)
    x, y = rng.integers(0, 8, 300), rng.integers(0, 8, 300)
    assert np.isfinite(_mi_discrete(x, y, correction="auto"))


def test_small_channel_rmse_beats_hard_switch(monkeypatch):
    # 8-symbol symmetric channel, error 0.2, n=100: the case where the hard
    # switch at 5 rows per occupied cell flip-flopped.
    k, e, n = 8, 0.2, 100
    truth = np.log(k) + (1 - e) * np.log(1 - e) + e * np.log(e / (k - 1))

    def rmse():
        errs = []
        for seed in range(100):
            rng = np.random.default_rng(seed)
            x = rng.integers(0, k, n)
            flip = rng.random(n) < e
            y = np.where(flip, (x + rng.integers(1, k, n)) % k, x)
            errs.append(_mi_discrete(x, y, correction="auto") / n - truth)
        return float(np.sqrt(np.mean(np.square(errs))))

    blended = rmse()
    monkeypatch.setattr(mi, "AUTO_RULE", "occupied:5")
    assert blended < rmse() - 0.02


def test_jackknife_matches_explicit_leave_one_out():
    def plugin(v):
        _, c = np.unique(v, return_counts=True)
        p = c / c.sum()
        return -(p * np.log(p)).sum()

    x = np.random.default_rng(12).integers(0, 6, 40)
    loo = np.mean([plugin(np.delete(x, i)) for i in range(40)])
    assert np.isclose(_entropy_jackknife(np.bincount(x), 40), 40 * plugin(x) - 39 * loo)


def test_jackknife_removes_most_of_the_null_bias():
    vals = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x, y = rng.integers(0, 8, 2_000), rng.integers(0, 8, 2_000)
        vals.append(_mi_discrete(x, y, correction="jackknife") / 2_000)
    assert abs(np.mean(vals)) < 0.25 * 49 / (2 * 2_000)
