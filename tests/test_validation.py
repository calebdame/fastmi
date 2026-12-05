"""Input validation for the public entry points."""

import numpy as np
import pytest

import pymutualinfo.mutual_information as mi_mod
from pymutualinfo import (
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)

SELECTORS = [
    select_features_by_mutual_information,
    select_features_by_mrmr,
    select_features_by_cmim,
    select_features_by_jmi,
]


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = (X[:, 0] > 0).astype(int)
    return X, y


@pytest.mark.parametrize("selector", SELECTORS)
def test_invalid_target_type_is_rejected(selector):
    X, y = _data()
    with pytest.raises(ValueError, match="target_type"):
        selector(X, y, target_type="nonsense")


@pytest.mark.parametrize("selector", SELECTORS)
def test_missing_target_values_are_rejected(selector):
    X, y = _data()
    y = y.astype(float)
    y[5] = np.nan
    with pytest.raises(ValueError, match="target contains missing values"):
        selector(X, y)


@pytest.mark.parametrize("selector", SELECTORS)
def test_one_dimensional_features_are_rejected(selector):
    X, y = _data()
    with pytest.raises(ValueError, match="2-dimensional"):
        selector(X[:, 0], y)


def test_sample_fraction_yielding_no_rows_is_rejected():
    X, y = _data()
    with pytest.raises(ValueError, match="no rows"):
        select_features_by_mutual_information(X, y, sample=0.001)


def test_empty_input_is_rejected():
    X, y = _data()
    with pytest.raises(ValueError, match="no rows"):
        pairwise_mutual_information(X[:0])


@pytest.mark.parametrize("bad", [-2, 0.5, 2.0, "2", True])
def test_invalid_n_jobs_is_rejected(bad):
    X, y = _data()
    with pytest.raises(ValueError, match="n_jobs"):
        select_features_by_mutual_information(X, y, n_jobs=bad)


def test_n_jobs_minus_one_on_single_cpu_machine(monkeypatch):
    monkeypatch.setattr(mi_mod, "cpu_count", lambda: 1)
    assert mi_mod._resolve_n_jobs(-1) == 1


def test_numpy_integer_n_jobs_is_accepted():
    assert mi_mod._resolve_n_jobs(np.int64(2)) == 2


@pytest.mark.parametrize("bad", [[1, 2, 3], (1, 2)])
def test_non_array_target_is_rejected(bad):
    X, _ = _data()
    with pytest.raises(TypeError):
        select_features_by_mutual_information(X[: len(bad)], bad)


def test_length_mismatch_is_rejected():
    X, y = _data()
    with pytest.raises(ValueError, match="same number of rows"):
        select_features_by_mutual_information(X, y[:-1])
