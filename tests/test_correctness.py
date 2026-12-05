"""Numerical correctness checks against analytic values and reference estimators."""

import numpy as np
import pytest
from sklearn.metrics import mutual_info_score

from pymutualinfo.mutual_information import (
    _mi_discrete,
    _mi_discrete_counter,
    select_features_by_mutual_information,
    pairwise_mutual_information,
)


def _bsc_mi(p: float) -> float:
    """Analytic MI (nats) of a binary symmetric channel with uniform input."""
    return np.log(2) + p * np.log(p) + (1 - p) * np.log(1 - p)


def test_binary_symmetric_channel_matches_analytic_mi():
    rng = np.random.default_rng(0)
    n = 100_000
    x = rng.integers(0, 2, n)
    y = x ^ (rng.random(n) < 0.1)
    estimate = _mi_discrete(x, y) / n
    assert estimate == pytest.approx(_bsc_mi(0.1), abs=5e-3)


def test_large_sample_matches_sklearn_plugin_estimate_in_nats():
    rng = np.random.default_rng(1)
    n = 100_000
    x = rng.integers(0, 4, n)
    y = (x + rng.integers(0, 3, n)) % 5
    estimate = _mi_discrete(x, y) / n
    # Same log base (nats) as sklearn; the shuffle correction is O(k/n) here.
    assert estimate == pytest.approx(mutual_info_score(x, y), abs=2e-3)


def test_bias_correction_centres_independent_variables_near_zero():
    estimates, plugin = [], []
    for seed in range(50):
        rng = np.random.default_rng(seed)
        a = rng.integers(0, 10, 100)
        b = rng.integers(0, 10, 100)
        estimates.append(_mi_discrete(a, b) / 100)
        plugin.append(mutual_info_score(a, b))
    # The plug-in estimator is strongly biased upwards at small n; the
    # shuffle-corrected estimator should be centred on zero.
    assert np.mean(plugin) > 0.3
    assert abs(np.mean(estimates)) < 0.05


def test_mi_is_invariant_to_relabelling():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 6, 2_000)
    y = (x // 2 + rng.integers(0, 2, 2_000)).astype(int)
    base = _mi_discrete(x, y)
    relabelled = _mi_discrete(x * 7 - 100, y + 1000)
    assert np.isclose(base, relabelled)


def test_counter_and_vectorized_agree_on_random_inputs():
    rng = np.random.default_rng(3)
    for _ in range(5):
        k1, k2 = rng.integers(1, 20, 2)
        x = rng.integers(0, k1, 400)
        y = rng.integers(0, k2, 400)
        assert np.isclose(_mi_discrete(x, y), _mi_discrete_counter(x, y))


def test_constant_feature_scores_zero():
    rng = np.random.default_rng(4)
    X = np.column_stack([np.full(100, 3.5), rng.normal(size=100)])
    y = rng.integers(0, 2, 100)
    scores = select_features_by_mutual_information(X, y, target_type="binary")
    assert scores[0] == 0.0


def test_gaussian_mi_is_in_the_right_range():
    rng = np.random.default_rng(5)
    rho = 0.8
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 20_000)
    true_mi = -0.5 * np.log(1 - rho**2)
    est = select_features_by_mutual_information(
        z[:, [0]], z[:, 1], target_type="continuous"
    )[0]
    # Histogram estimators underestimate continuous MI; it must still be close.
    assert 0.8 * true_mi < est < 1.05 * true_mi


def test_pairwise_matrix_has_zero_diagonal_and_detects_duplicates():
    rng = np.random.default_rng(6)
    a = rng.integers(0, 5, 500)
    X = np.column_stack([a, a, rng.integers(0, 5, 500)])
    m = pairwise_mutual_information(X)
    assert np.allclose(np.diag(m), 0.0)
    assert m[0, 1] > 1.0
    assert abs(m[0, 2]) < 0.05


def test_high_cardinality_uses_sparse_counts_and_matches_reference():
    # A dense 20k x 20k joint table would need ~3 GB; the sparse path must be
    # used and agree with the Counter reference implementation.
    rng = np.random.default_rng(7)
    x = rng.integers(0, 20_000, 20_000)
    y = rng.integers(0, 20_000, 20_000)
    assert np.isclose(_mi_discrete(x, y), _mi_discrete_counter(x, y))


def test_large_integer_ids_are_not_merged_by_float_precision():
    # Above 2**24 float32 can only represent every 2nd/4th integer, which used
    # to merge neighbouring IDs and destroy the information in ``id % 4``.
    # The IDs are nominal, so they are declared as categories.
    ids = 2**25 + np.repeat(np.arange(400), 10)
    y = (ids % 4 == 1).astype(int)
    score = select_features_by_mutual_information(ids.reshape(-1, 1), y, discrete_features=[0])[0]
    assert score > 0.3
    m = pairwise_mutual_information(np.column_stack([ids, ids % 4]), discrete_features=True)
    assert m[0, 1] > 0.8
