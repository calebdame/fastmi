"""Missing-value handling across the MI and feature-selection entry points."""

import numpy as np
import pytest

from pymutualinfo import (
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)
from pymutualinfo.utils import discretize_with_missing


def _data_with_nans():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    y = (X[:, 0] + 0.5 * X[:, 2] > 0).astype(int)
    X_nan = X.copy()
    X_nan[::7, 1] = np.nan
    X_nan[::11, 2] = np.nan
    return X, X_nan, y


def test_discretize_with_missing_assigns_nan_its_own_label():
    values = np.array([0.5, np.nan, 1.5, 0.5, np.nan])
    out = discretize_with_missing(values)
    assert not np.isnan(out).any()
    assert out[1] == out[4]
    assert out[1] not in set(out[[0, 2, 3]])


def test_discretize_with_missing_without_nans_matches_discretize():
    from pymutualinfo.utils import discretize

    values = np.random.default_rng(1).normal(size=200)
    assert np.array_equal(discretize_with_missing(values), discretize(values))


def test_mi_scores_handle_missing_features():
    _, X_nan, y = _data_with_nans()
    scores = select_features_by_mutual_information(X_nan, y)
    assert np.isfinite(scores).all()


def test_pairwise_handles_missing_features():
    X, X_nan, _ = _data_with_nans()
    full = pairwise_mutual_information(X)
    with_nan = pairwise_mutual_information(X_nan)
    assert np.isfinite(with_nan).all()
    # Columns without NaNs are unaffected.
    assert np.isclose(full[0, 3], with_nan[0, 3])


@pytest.mark.parametrize(
    "selector", [select_features_by_mrmr, select_features_by_cmim, select_features_by_jmi]
)
def test_selectors_handle_missing_features(selector):
    _, X_nan, y = _data_with_nans()
    ranking = selector(X_nan, y, target_type="binary")
    assert sorted(ranking.tolist()) == [0, 1, 2, 3]
    assert ranking[0] == 0


def test_missing_value_path_matches_string_label_reference():
    # Reference: the original implementation labelled missing entries with the
    # string "NaN", appended after the observed rows.
    from pymutualinfo.mutual_information import _mi_discrete
    from pymutualinfo.utils import discretize

    rng = np.random.default_rng(3)
    x = rng.normal(size=500)
    x[rng.random(500) < 0.2] = np.nan
    y = (rng.normal(size=500) + np.nan_to_num(x) > 0).astype(int)
    mask = np.isnan(x)
    ref_feature = np.concatenate([discretize(x[~mask]), np.full(mask.sum(), "NaN")])
    ref_target = np.concatenate([y[~mask], y[mask]])
    expected = _mi_discrete(ref_feature, ref_target) / 500
    score = select_features_by_mutual_information(
        x.reshape(-1, 1), y, binning="fd", bias_correction="shuffle"
    )[0]
    assert np.isclose(score, max(expected, 0.0))
