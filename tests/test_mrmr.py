import numpy as np
import pandas as pd
import pytest

from pymutualinfo.mutual_information import pairwise_mutual_information, select_features_by_mrmr


def test_pairwise_matrix_shape():
    df = pd.DataFrame(np.random.randint(0, 5, size=(50, 3)), columns=["a", "b", "c"])
    matrix = pairwise_mutual_information(df, n_jobs=1)
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix, matrix.T)


@pytest.mark.parametrize("backend", ["multiprocessing", "joblib"])
def test_pairwise_parallel_consistency(backend):
    df = pd.DataFrame(np.random.randint(0, 5, size=(100, 4)), columns=list("abcd"))
    serial = pairwise_mutual_information(df, n_jobs=1)
    parallel = pairwise_mutual_information(df, n_jobs=2, backend=backend)
    assert serial.shape == parallel.shape == (4, 4)
    assert np.allclose(serial, serial.T)
    assert np.allclose(parallel, parallel.T)


def test_mrmr_ranking():
    np.random.seed(42)
    n = 200
    x1 = np.random.randint(0, 5, size=n)
    x2 = x1.copy()
    x3 = np.random.randint(0, 5, size=n)
    target = (x1 > 2).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})

    ranking = select_features_by_mrmr(df, target, target_type="binary", n_jobs=1)
    assert ranking[0] in (0, 1) and ranking[1] == 2
    ranking2, rel, red = select_features_by_mrmr(
        df, target, target_type="binary", return_scores=True, n_jobs=2
    )
    assert ranking2[0] in (0, 1) and rel.shape == (3,) and red.shape == (3, 3)


@pytest.mark.parametrize("backend", ["multiprocessing", "joblib"])
def test_mrmr_parallel_consistency(backend):
    np.random.seed(0)
    df = pd.DataFrame(np.random.randint(0, 5, size=(150, 3)), columns=list("xyz"))
    target = (df["x"] > 2).astype(int)
    serial = select_features_by_mrmr(df, target, target_type="binary", n_jobs=1)
    parallel = select_features_by_mrmr(
        df, target, target_type="binary", n_jobs=2, backend=backend
    )
    assert tuple(serial) == tuple(parallel)
