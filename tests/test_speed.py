"""Faster code paths must give the same results as the reference ones."""

import subprocess
import sys

import numpy as np
import pytest

import pymutualinfo
from pymutualinfo import pairwise_mutual_information, select_features_by_mrmr
from pymutualinfo.mutual_information import _factorize, _mi_discrete
from pymutualinfo.utils import discretize_with_missing


def test_factorize_matches_unique():
    rng = np.random.default_rng(16)
    for values in (
        rng.integers(-5, 40, 1_000),
        rng.integers(0, 2**40, 100),  # wide range: falls back to np.unique
        rng.standard_normal(50),
        np.array([3, 3, 3]),
    ):
        uniq, inv = _factorize(values)
        ref_uniq, ref_inv = np.unique(values, return_inverse=True)
        assert np.array_equal(uniq, ref_uniq)
        assert np.array_equal(inv, ref_inv.reshape(-1))


def _mixed_matrix(n=1_500, p=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    X[:, 1] = np.exp(2 * X[:, 0]) + 0.1 * rng.standard_normal(n)
    X[:, 2] = rng.integers(0, 5, n)
    X[:, 3] = np.where(rng.random(n) < 0.6, 0.0, X[:, 3])
    return X


@pytest.mark.parametrize("correction", ["auto", "shuffle", "miller_madow"])
def test_pairwise_codes_match_per_pair_reference(correction):
    X = _mixed_matrix()
    got = pairwise_mutual_information(X, bias_correction=correction)
    kwargs = {"method": "hybrid", "n_bins": "half_cbrt", "max_categories": 32}
    disc = [discretize_with_missing(X[:, i], **kwargs) for i in range(X.shape[1])]
    ref = np.zeros_like(got)
    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            v = max(_mi_discrete(disc[i], disc[j], correction=correction) / X.shape[0], 0.0)
            ref[i, j] = ref[j, i] = v
    assert np.array_equal(got, ref)


@pytest.mark.parametrize("backend", ["multiprocessing", "joblib"])
def test_parallel_pairwise_and_mrmr_match_serial(backend):
    X = _mixed_matrix(seed=1)
    y = (X[:, 0] + X[:, 4] > 0).astype(int)
    assert np.array_equal(
        pairwise_mutual_information(X, n_jobs=2, backend=backend), pairwise_mutual_information(X)
    )
    assert np.array_equal(
        select_features_by_mrmr(X, y, n_jobs=2, backend=backend), select_features_by_mrmr(X, y)
    )


def test_importing_fastmi_does_not_import_scikit_learn():
    code = "import sys, pymutualinfo; print('sklearn' in sys.modules, 'scipy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_selectors_are_loaded_on_access():
    assert pymutualinfo.MRMRSelector.__name__ == "MRMRSelector"
    from pymutualinfo import CMIMSelector, FastMISelector, JMISelector  # noqa: F401

    with pytest.raises(AttributeError):
        pymutualinfo.NotASelector  # noqa: B018
