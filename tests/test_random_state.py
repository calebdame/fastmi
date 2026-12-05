"""Reproducible row sampling via random_state."""

import numpy as np
import pytest
from sklearn.base import clone

from pymutualinfo import (
    FastMISelector,
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    y = (X[:, 0] + rng.normal(size=400) > 0).astype(int)
    return X, y


def test_same_seed_gives_same_scores_and_different_seeds_differ():
    X, y = _data()
    a = select_features_by_mutual_information(X, y, sample=0.5, random_state=1)
    b = select_features_by_mutual_information(X, y, sample=0.5, random_state=1)
    c = select_features_by_mutual_information(X, y, sample=0.5, random_state=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_generator_and_randomstate_are_accepted():
    X, y = _data()
    a = select_features_by_mutual_information(
        X, y, sample=0.5, random_state=np.random.default_rng(5)
    )
    b = select_features_by_mutual_information(
        X, y, sample=0.5, random_state=np.random.default_rng(5)
    )
    assert np.array_equal(a, b)
    c = select_features_by_mutual_information(
        X, y, sample=0.5, random_state=np.random.RandomState(5)
    )
    assert c.shape == (4,)


def test_none_keeps_using_global_numpy_seed():
    X, y = _data()
    np.random.seed(3)
    a = select_features_by_mutual_information(X, y, sample=0.5)
    np.random.seed(3)
    b = select_features_by_mutual_information(X, y, sample=0.5)
    assert np.array_equal(a, b)


def test_pairwise_random_state():
    X, _ = _data()
    a = pairwise_mutual_information(X, sample=0.5, random_state=4)
    b = pairwise_mutual_information(X, sample=0.5, random_state=4)
    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "ranker", [select_features_by_mrmr, select_features_by_cmim, select_features_by_jmi]
)
def test_rankers_random_state(ranker):
    X, y = _data()
    a = ranker(X, y, sample=0.5, random_state=7, return_scores=True)
    b = ranker(X, y, sample=0.5, random_state=7, return_scores=True)
    for left, right in zip(a, b):
        assert np.array_equal(left, right)


def test_selector_exposes_random_state_param():
    X, y = _data()
    sel = FastMISelector(sample=0.5, random_state=9)
    assert clone(sel).get_params()["random_state"] == 9
    r1 = sel.fit(X, y).ranking_
    r2 = clone(sel).fit(X, y).ranking_
    assert np.array_equal(r1, r2)
