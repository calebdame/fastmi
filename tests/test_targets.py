"""Target handling: label types and target_type across all selectors."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymutualinfo import (
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)

RANKERS = [select_features_by_mrmr, select_features_by_cmim, select_features_by_jmi]


def _data():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, size=(400, 4)).astype(float)
    y = ((X[:, 0] + X[:, 2] + rng.integers(0, 2, 400)) % 3).astype(int)
    return X, y


@pytest.mark.parametrize("ranker", RANKERS)
def test_string_labels_rank_like_integer_labels(ranker):
    X, y = _data()
    labels = np.array(["low", "mid", "high"], dtype=object)[y]
    expected = ranker(X, y, target_type="classification")
    assert ranker(X, labels, target_type="classification").tolist() == expected.tolist()
    cat = pd.Series(pd.Categorical(labels))
    assert ranker(X, cat, target_type="classification").tolist() == expected.tolist()


@pytest.mark.parametrize("ranker", [select_features_by_mrmr, select_features_by_cmim])
def test_non_integer_class_labels_are_not_binned(ranker):
    X, y = _data()
    float_labels = np.array([0.5, 1.25, 2.75])[y]
    _, rel_int, _ = ranker(X, y, target_type="classification", return_scores=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, rel_float, _ = ranker(
            X, float_labels, target_type="classification", return_scores=True
        )
    assert np.allclose(rel_int, rel_float)


@pytest.mark.parametrize("ranker", RANKERS)
def test_continuous_target_is_discretised(ranker):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 3))
    y = X[:, 1] * 2 + 0.1 * rng.normal(size=500)
    ranking = ranker(X, y, target_type="regression")
    assert ranking[0] == 1


def test_warns_when_discrete_target_type_gets_continuous_values():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 2))
    with pytest.warns(UserWarning, match="target_type='continuous'"):
        select_features_by_mutual_information(X, rng.normal(size=100))


def test_no_warning_for_integer_valued_float_labels():
    X, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_features_by_mrmr(X, y.astype(float), target_type="binary")
