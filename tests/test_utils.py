import numpy as np

from pymutualinfo.utils import discretize


def test_discretize_integers():
    arr = np.arange(10)
    result = discretize(arr)
    assert np.array_equal(result, arr)


def test_discretize_constant():
    arr = np.ones(5)
    result = discretize(arr)
    assert np.array_equal(result, arr)


def test_discretize_general():
    np.random.seed(0)
    arr = np.random.normal(size=100)
    result = discretize(arr)
    assert len(result) == 100
    assert result.dtype.kind in {"i", "u"}


def test_discretize_is_deterministic_without_global_seed():
    rng = np.random.default_rng(0)
    arr = rng.normal(size=1_000)
    np.random.seed(1)
    first = discretize(arr)
    np.random.seed(2)
    second = discretize(arr)
    assert np.array_equal(first, second)


def test_discretize_matches_numpy_histogram_bins():
    rng = np.random.default_rng(1)
    arr = rng.normal(size=1_000)
    edges = np.histogram_bin_edges(arr, bins="fd")
    labels = discretize(arr)
    assert labels.min() == 0
    assert labels.max() == len(edges) - 2
    counts, _ = np.histogram(arr, bins=edges)
    assert np.array_equal(np.bincount(labels, minlength=len(counts)), counts)


def test_discretize_bins_large_magnitude_continuous_values():
    rng = np.random.default_rng(2)
    arr = 1e6 + rng.normal(size=1_000) * 100.0
    result = discretize(arr)
    assert len(np.unique(result)) < 100


def test_discretize_bins_tiny_scale_continuous_values():
    rng = np.random.default_rng(3)
    arr = rng.normal(size=1_000) * 1e-10
    result = discretize(arr)
    assert len(np.unique(result)) < 100


def test_discretize_keeps_integer_valued_floats():
    arr = np.array([-3.0, 0.0, 2.0, 2.0, 7.0])
    assert np.array_equal(discretize(arr), arr)


def test_discretize_empty():
    assert discretize(np.array([], dtype=float)).size == 0


def test_discretize_tiny_iqr_does_not_explode_bin_count():
    # IQR ~1e-26 against a range of 1 would request ~1e26 FD bins.
    arr = np.array([1.0, 1.0, 1.0, 9.7e-27] + [0.0] * 9)
    assert np.array_equal(discretize(arr), arr)


def test_discretize_zero_inflated_heavy_tail_stays_bounded():
    rng = np.random.default_rng(4)
    arr = np.where(rng.random(10_000) < 0.8, 0.0, rng.standard_cauchy(10_000) * 1e-6)
    arr[0] = 1e6
    result = discretize(arr)
    assert result.shape == arr.shape
