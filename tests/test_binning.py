import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import mutual_info_score

from pymutualinfo import (
    MRMRSelector,
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)
from pymutualinfo.binning import (
    BIN_COUNT_RULES,
    EQUAL_WIDTH_METHODS,
    equal_frequency_codes,
    resolve_n_bins,
)
from pymutualinfo.mutual_information import BIAS_CORRECTIONS, _mi_discrete
from pymutualinfo.utils import discretize, discretize_with_missing


def _same_partition(a, b):
    """True when two label arrays induce the same partition of the rows."""
    pairs = np.unique(np.stack([a, b]), axis=1)
    return pairs.shape[1] == len(np.unique(a)) == len(np.unique(b))


@pytest.mark.parametrize("method", ["quantile", "hybrid"])
def test_equal_frequency_is_invariant_to_monotone_transforms(method):
    x = np.random.default_rng(0).standard_normal(2_000)
    base = discretize(x, method)
    for transformed in (np.exp(3 * x), x**3, np.arctan(x), 1e9 + x):
        assert np.array_equal(discretize(transformed, method), base)


def test_equal_frequency_bins_are_balanced():
    x = np.random.default_rng(1).lognormal(size=10_000)
    labels = discretize(x, "quantile", n_bins=10)
    counts = np.bincount(labels)
    assert len(counts) == 10
    assert counts.min() >= 990 and counts.max() <= 1010


def test_ties_are_never_split():
    rng = np.random.default_rng(2)
    x = np.round(rng.standard_normal(5_000), 1)
    labels = discretize(x, "quantile", n_bins=7)
    for v in np.unique(x):
        assert len(np.unique(labels[x == v])) == 1


def test_hybrid_gives_point_masses_their_own_bin():
    rng = np.random.default_rng(3)
    x = np.where(rng.random(10_000) < 0.6, 0.0, rng.exponential(size=10_000))
    labels = discretize(x, "hybrid", n_bins=10)
    zero_label = np.unique(labels[x == 0])
    assert zero_label.size == 1
    assert not np.isin(zero_label, labels[x != 0]).any()
    # The continuous remainder keeps bins of about n / n_bins rows.
    rest = np.bincount(labels[x != 0])
    rest = rest[rest > 0]
    assert len(rest) == 4 and rest.min() > 900


def test_quantile_merges_point_mass_with_neighbours():
    rng = np.random.default_rng(3)
    x = np.where(rng.random(10_000) < 0.6, 0.0, rng.exponential(size=10_000))
    labels = discretize(x, "quantile", n_bins=10)
    zero_label = np.unique(labels[x == 0])
    assert zero_label.size == 1


def test_low_cardinality_floats_keep_their_values():
    x = np.repeat([0.5, 1.5, 2.25], 100)
    labels = discretize(x, "hybrid", n_bins=10)
    assert _same_partition(labels, x)


@pytest.mark.parametrize("method", EQUAL_WIDTH_METHODS[1:] + ("uniform",))
def test_equal_width_rules_never_fall_back_to_raw_values(method):
    rng = np.random.default_rng(4)
    x = rng.standard_cauchy(5_000)
    labels = discretize(x, method)
    assert labels.dtype.kind in "iu"
    assert 1 <= len(np.unique(labels)) <= len(np.unique(x))


def test_fd_default_is_unchanged_and_max_bins_caps_it():
    x = np.random.default_rng(5).standard_cauchy(10_000)
    # Legacy FD keeps every distinct value for this input ...
    assert np.array_equal(discretize(x), x)
    # ... while a cap bins it.
    capped = discretize(x, "fd", max_bins=20)
    assert len(np.unique(capped)) <= 20


def test_integer_columns():
    ids = np.arange(5_000, dtype=float)
    # Legacy: integer-valued input is never binned.
    assert np.array_equal(discretize(ids), ids)
    # Other rules bin it by default ...
    assert len(np.unique(discretize(ids, "hybrid", n_bins=8))) == 8
    # ... unless it has at most max_categories distinct values.
    small = np.arange(30, dtype=float).repeat(10)
    assert np.array_equal(discretize(small, "hybrid", n_bins=8, max_categories=64), small)
    assert len(np.unique(discretize(small, "hybrid", n_bins=8))) == 8
    assert len(np.unique(discretize(ids, "fd", max_categories=10, max_bins=12))) <= 12


def test_discretize_with_missing_passes_options():
    x = np.random.default_rng(6).standard_normal(1_000)
    x[::10] = np.nan
    labels = discretize_with_missing(x, method="quantile", n_bins=4)
    assert len(np.unique(labels)) == 5


def test_bin_count_rules():
    assert resolve_n_bins(1000, "cbrt") == 10
    assert resolve_n_bins(1000, "half_cbrt") == 5
    assert resolve_n_bins(1000, 7) == 7
    assert set(BIN_COUNT_RULES) >= {"cbrt", "half_cbrt", "2cbrt", "sqrt", "sturges"}
    with pytest.raises(ValueError):
        resolve_n_bins(1000, "nope")
    with pytest.raises(ValueError):
        resolve_n_bins(1000, 0)
    with pytest.raises(ValueError):
        discretize(np.random.default_rng(0).random(10), "nope")


def test_equal_frequency_codes_handles_all_heavy():
    x = np.repeat([1.0, 2.0], 50)
    assert _same_partition(equal_frequency_codes(x, 2, separate_point_masses=True), x)


# --- bias corrections -------------------------------------------------------


def _independent(n=2_000, k=8, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, k, n), rng.integers(0, k, n)


def test_plugin_matches_sklearn():
    x, y = _independent()
    assert np.isclose(_mi_discrete(x, y, correction="none") / x.size, mutual_info_score(x, y))


def test_miller_madow_formula():
    x, y = _independent()
    plugin = mutual_info_score(x, y)
    expected = plugin - (64 - 8 - 8 + 1) / (2 * x.size)
    assert np.isclose(_mi_discrete(x, y, correction="miller_madow") / x.size, expected)


def test_default_correction_is_the_legacy_single_shuffle():
    x, y = _independent()
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(np.unique(y, return_inverse=True)[1])
    legacy = mutual_info_score(x, y) - mutual_info_score(x, shuffled)
    assert np.isclose(_mi_discrete(x, y) / x.size, legacy)


@pytest.mark.parametrize("correction", [c for c in BIAS_CORRECTIONS if c != "none"])
def test_corrections_remove_most_of_the_null_bias(correction):
    vals = [_mi_discrete(*_independent(seed=s), correction=correction) / 2_000 for s in range(20)]
    plugin_bias = 49 / (2 * 2_000)
    if correction == "chao_shen":  # only corrects unseen cells; none here
        assert abs(np.mean(vals) - plugin_bias) < 0.004
    else:
        assert abs(np.mean(vals)) < 0.25 * plugin_bias


def test_expected_correction_uses_permutation_expectation():
    from sklearn.metrics import adjusted_mutual_info_score  # noqa: F401  (EMI lives there)

    x, y = _independent(n=300, k=4)
    plugin = mutual_info_score(x, y)
    from scipy.sparse import csr_matrix
    from sklearn.metrics.cluster import contingency_matrix
    from sklearn.metrics.cluster._expected_mutual_info_fast import expected_mutual_information

    emi = expected_mutual_information(csr_matrix(contingency_matrix(x, y)), 300)
    assert np.isclose(_mi_discrete(x, y, correction="expected") / 300, plugin - emi)


def test_unknown_correction_raises():
    x, y = _independent()
    with pytest.raises(ValueError):
        _mi_discrete(x, y, correction="nope")


# --- public API -------------------------------------------------------------


def _dataset(n=3_000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 4))
    y = z[:, 0] + 0.5 * z[:, 1] + rng.standard_normal(n)
    return z, y


def test_scores_with_rank_binning_ignore_marginal_shape():
    X, y = _dataset()
    Xt = np.column_stack([np.exp(3 * X[:, 0]), X[:, 1] ** 3, np.arctan(X[:, 2]), 1e7 + X[:, 3]])
    kw = dict(target_type="continuous", binning="hybrid", n_bins="half_cbrt", bias_correction="miller_madow")
    a = select_features_by_mutual_information(X, y, **kw)
    b = select_features_by_mutual_information(Xt, np.exp(y), **kw)
    assert np.allclose(a, b)
    assert np.argmax(a) == 0


def test_public_functions_accept_estimator_options():
    X, y = _dataset(n=800)
    yb = (y > 0).astype(int)
    kw = dict(binning="quantile", n_bins=6, bias_correction="shuffle_mean")
    assert pairwise_mutual_information(X, **kw).shape == (4, 4)
    for fn in (select_features_by_mrmr, select_features_by_cmim, select_features_by_jmi):
        assert sorted(fn(X, yb, **kw)) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        select_features_by_mutual_information(X, yb, binning="nope")
    with pytest.raises(ValueError):
        select_features_by_mutual_information(X, yb, bias_correction="nope")
    with pytest.raises(ValueError):
        select_features_by_mutual_information(X, yb, binning="hybrid", n_bins="nope")


def test_many_classes_are_not_binned_in_rankers():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 40, 4_000)
    X = np.column_stack([y + 0.1 * rng.standard_normal(4_000), rng.standard_normal(4_000)])
    ranking, relevance, _ = select_features_by_mrmr(
        X, y, target_type="classification", binning="hybrid", n_bins=8, return_scores=True
    )
    assert ranking[0] == 0
    # With 8 equal-frequency bins on X and 40 untouched classes, I(X;Y) is close to log(8).
    assert relevance[0] > 0.9 * np.log(8)


def test_selectors_expose_estimator_options():
    sel = MRMRSelector(k_features=2, binning="hybrid", n_bins="cbrt", bias_correction="miller_madow")
    params = clone(sel).get_params()
    assert params["binning"] == "hybrid" and params["bias_correction"] == "miller_madow"
    X, y = _dataset(n=600)
    assert sel.fit(X, (y > 0).astype(int)).transform(X).shape == (600, 2)


# --- defaults and categorical columns -----------------------------------------


def test_defaults_are_rank_binning_with_auto_correction():
    from pymutualinfo import mutual_information as mi

    assert (mi.DEFAULT_BINNING, mi.DEFAULT_N_BINS, mi.DEFAULT_BIAS_CORRECTION) == (
        "hybrid",
        "half_cbrt",
        "auto",
    )
    kwargs, correction = mi._resolve_estimator_options(None, None, None)
    assert kwargs == {"method": "hybrid", "n_bins": "half_cbrt", "max_categories": 32}
    assert correction == "auto"
    # Choosing a rule without n_bins uses that rule's own default bin count.
    assert mi._resolve_estimator_options("quantile", None, None)[0] == {
        "method": "quantile",
        "max_categories": 32,
    }
    assert mi._resolve_estimator_options("fd", None, "shuffle") == ({"method": "fd"}, "shuffle")


def test_auto_correction_switches_on_table_fill():
    rng = np.random.default_rng(8)
    x, y = rng.integers(0, 4, 2_000), rng.integers(0, 4, 2_000)
    assert _mi_discrete(x, y, correction="auto") == _mi_discrete(x, y, correction="miller_madow")
    x, y = rng.integers(0, 30, 300), rng.integers(0, 30, 300)
    assert _mi_discrete(x, y, correction="auto") == _mi_discrete(x, y, correction="shuffle_mean")


def test_default_scores_handle_heavy_tails_and_integer_counts():
    rng = np.random.default_rng(9)
    z = rng.standard_normal((5_000, 3))
    y = z.sum(axis=1) + rng.standard_normal(5_000)
    X = np.column_stack([
        np.tan(np.pi * (0.5 - 0.5 * np.tanh(z[:, 0]))),  # Cauchy-like tails
        np.round(30_000 * np.exp(0.8 * z[:, 1])),  # high-cardinality integer counts
        z[:, 2],
    ])
    scores = select_features_by_mutual_information(X, y, target_type="continuous")
    legacy = select_features_by_mutual_information(
        X, y, target_type="continuous", binning="fd", bias_correction="shuffle"
    )
    # Same true MI for all three; FD scores the first two (almost) zero.
    assert scores.min() > 0.6 * scores.max()
    assert legacy[:2].max() < 0.2 * legacy[2]


def test_small_integer_columns_stay_categories_by_default():
    rng = np.random.default_rng(10)
    day = rng.integers(0, 7, 3_000).astype(float)
    y = (day == 3).astype(int)
    # k = ceil(3000 ** (1/3) / 2) = 8 > 7 anyway; with n_bins=2 the 7 levels
    # must still not be merged because of max_categories.
    score = select_features_by_mutual_information(day[:, None], y, n_bins=2, binning="hybrid")[0]
    assert score > 0.35


def test_discrete_features_mask_and_encoding():
    import pandas as pd
    from pymutualinfo.mutual_information import _discrete_mask

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "x"], "c": [1, 2, 3]})
    assert _discrete_mask(df, None, None).tolist() == [False, False, False]
    assert _discrete_mask(df, "auto", "label").tolist() == [False, True, False]
    assert _discrete_mask(df, [2], "label").tolist() == [False, False, True]
    assert _discrete_mask(df, np.array([True, False, False]), None).tolist() == [True, False, False]
    assert _discrete_mask(df, True, None).all()
    with pytest.raises(ValueError):
        _discrete_mask(df, [5], None)
    with pytest.raises(ValueError):
        _discrete_mask(df, np.array([True]), None)


def test_label_encoded_categories_are_not_binned():
    import pandas as pd

    rng = np.random.default_rng(11)
    cats = rng.integers(0, 200, 4_000)
    names = np.array([f"c{i:03d}" for i in range(200)])
    y = (cats % 2).astype(int)
    df = pd.DataFrame({"city": names[cats], "noise": rng.standard_normal(4_000)})
    scores = select_features_by_mutual_information(df, y, encoding="label")
    # Each category determines y; rank-binning the codes would mix parities.
    assert scores[0] > 0.5
    ranking = select_features_by_mrmr(df, y, encoding="label")
    assert ranking[0] == 0
