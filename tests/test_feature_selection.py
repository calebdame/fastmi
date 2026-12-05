import numpy as np
import pandas as pd
import pytest

from pymutualinfo.feature_selection import select_features_by_cmim, select_features_by_jmi


def _make_dataset():
    np.random.seed(0)
    n = 200
    x1 = np.random.randint(0, 5, size=n)
    x2 = x1.copy()
    x3 = np.random.randint(0, 5, size=n)
    target = ((x1 > 2) | (x3 > 2)).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    return df, target


def test_cmim_ranking():
    df, target = _make_dataset()
    ranking, relevance, redundancy = select_features_by_cmim(
        df, target, target_type="binary", n_jobs=1, return_scores=True
    )
    assert set(ranking[:2]) == {0, 2}
    assert ranking[2] == 1

    n_features = df.shape[1]
    assert ranking.shape == (n_features,)

    assert isinstance(relevance, np.ndarray)
    assert relevance.shape == (n_features,)
    assert np.issubdtype(relevance.dtype, np.floating)

    assert isinstance(redundancy, np.ndarray)
    assert redundancy.shape == (n_features, n_features)
    assert np.issubdtype(redundancy.dtype, np.floating)
    assert np.allclose(redundancy, redundancy.T)
    assert np.allclose(np.diag(redundancy), 0.0)
    # x1 and x2 are duplicates so their mutual information should exceed others
    assert redundancy[0, 1] > redundancy[0, 2]


def test_jmi_ranking():
    df, target = _make_dataset()
    ranking, scores = select_features_by_jmi(
        df, target, target_type="binary", n_jobs=1, return_scores=True
    )
    assert set(ranking[:2]) == {0, 2}
    assert ranking[2] == 1

    n_features = df.shape[1]
    assert ranking.shape == (n_features,)

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (n_features,)
    assert np.issubdtype(scores.dtype, np.floating)


def test_cmim_sample():
    df, target = _make_dataset()
    full = select_features_by_cmim(df, target, target_type="binary", n_jobs=1)
    sampled = select_features_by_cmim(
        df, target, target_type="binary", n_jobs=1, sample=0.5
    )
    n_features = df.shape[1]
    assert full.shape == sampled.shape == (n_features,)
    assert set(sampled) == set(range(n_features))


def test_jmi_sample():
    df, target = _make_dataset()
    full = select_features_by_jmi(df, target, target_type="binary", n_jobs=1)
    sampled = select_features_by_jmi(
        df, target, target_type="binary", n_jobs=1, sample=0.5
    )
    n_features = df.shape[1]
    assert full.shape == sampled.shape == (n_features,)
    assert set(sampled) == set(range(n_features))


def test_cmim_rejects_removed_early_stopping_argument():
    df, target = _make_dataset()
    with pytest.raises(TypeError):
        select_features_by_cmim(df, target, early_stopping=True)


def test_cmim_thresholds():
    df, target = _make_dataset()
    df["x4"] = np.random.randint(0, 5, size=len(df))
    ranking = select_features_by_cmim(
        df, target, target_type="binary", n_jobs=1, min_relevance=0.05
    )
    assert ranking.shape[0] == 3
    assert set(ranking) == {0, 1, 2}
    ranking2 = select_features_by_cmim(
        df, target, target_type="binary", n_jobs=1, min_redundancy=0.1
    )
    assert ranking2.shape[0] == 2
    assert set(ranking2) == {0, 1}


@pytest.mark.parametrize("backend", ["multiprocessing", "joblib"])
def test_cmim_parallel_consistency(backend):
    df, target = _make_dataset()
    serial = select_features_by_cmim(df, target, target_type="binary", n_jobs=1)
    parallel = select_features_by_cmim(
        df, target, target_type="binary", n_jobs=2, backend=backend
    )
    assert tuple(serial) == tuple(parallel)


@pytest.mark.parametrize("backend", ["multiprocessing", "joblib"])
def test_jmi_parallel_consistency(backend):
    df, target = _make_dataset()
    serial = select_features_by_jmi(df, target, target_type="binary", n_jobs=1)
    parallel = select_features_by_jmi(
        df, target, target_type="binary", n_jobs=2, backend=backend
    )
    assert tuple(serial) == tuple(parallel)


def _cmim_reference(X, y):
    """Direct (non-incremental) CMIM ranking used as an oracle."""
    from pymutualinfo.feature_selection import _encode_pair
    from pymutualinfo.mutual_information import _mi_discrete, _route_pairwise_mi
    from pymutualinfo.utils import discretize

    X = np.asarray(X, dtype=np.float64)
    # Rankings use the unclipped estimates.
    full = _route_pairwise_mi(np.column_stack([X, y]).astype(float), 1, False, "joblib")
    p = X.shape[1]
    relevance, redundancy = full[:p, p], full[:p, :p]
    disc = np.column_stack([discretize(X[:, i]) for i in range(p)])
    disc_y = discretize(np.asarray(y, dtype=np.float64))
    n = len(y)
    selected, remaining = [], list(range(p))
    while remaining:
        scores = []
        for idx in remaining:
            if not selected:
                scores.append(relevance[idx])
                continue
            scores.append(
                min(
                    _mi_discrete(disc[:, idx], _encode_pair(disc_y, disc[:, s])) / n
                    - redundancy[idx, s]
                    for s in selected
                )
            )
        best = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining.remove(best)
    return selected


@pytest.mark.parametrize("seed", range(5))
def test_cmim_matches_direct_reference(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 4, size=(300, 7)).astype(float)
    X[:, 3] = X[:, 0]
    y = ((X[:, 0] + X[:, 5] + rng.integers(0, 2, 300)) > 3).astype(int)
    # The oracle uses the internal defaults (FD binning, one shuffle).
    ranking = select_features_by_cmim(X, y, binning="fd", bias_correction="shuffle")
    assert ranking.tolist() == _cmim_reference(X, y)
