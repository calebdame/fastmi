"""Score clipping and handling of infinite values."""

import numpy as np
import pytest

from pymutualinfo import (
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)
from pymutualinfo.mutual_information import _resolve_estimator_options, _route_pairwise_mi


def _independent():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 10, size=(60, 30)).astype(float)
    y = rng.integers(0, 2, 60)
    return X, y


def test_mi_scores_are_clipped_at_zero():
    X, y = _independent()
    scores = select_features_by_mutual_information(X, y)
    assert (scores >= 0).all()
    assert (scores == 0).any()


def test_pairwise_matrix_is_clipped_but_rankers_use_raw_estimates():
    X, y = _independent()
    binning, correction = _resolve_estimator_options(None, None, None)
    raw = _route_pairwise_mi(X, 1, False, "joblib", binning=binning, correction=correction)
    assert (raw < 0).any()
    clipped = pairwise_mutual_information(X)
    assert np.array_equal(clipped, np.maximum(raw, 0.0))
    for ranker in (select_features_by_mrmr, select_features_by_cmim):
        _, rel, red = ranker(X, y, return_scores=True)
        assert (rel >= 0).all() and (red >= 0).all()


def test_inf_values_warn_and_are_treated_as_missing():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] > 0).astype(int)
    X_inf = X.copy()
    X_inf[::10, 0] = np.inf
    X_inf[5::10, 0] = -np.inf
    X_nan = X_inf.copy()
    X_nan[np.isinf(X_nan)] = np.nan
    with pytest.warns(UserWarning, match=r"columns \[0\]"):
        with_inf = select_features_by_mutual_information(X_inf, y)
    assert with_inf[0] > 0.1
    assert np.array_equal(with_inf, select_features_by_mutual_information(X_nan, y))
    assert np.isinf(X_inf).sum() == 60  # input not modified
    with pytest.warns(UserWarning):
        pairwise_mutual_information(X_inf)
