"""pairwise_interaction_information: synergy and redundancy of feature pairs."""

import numpy as np
import pandas as pd

from pymutualinfo import pairwise_interaction_information, select_features_by_mutual_information


def test_finds_xor_pairs():
    rng = np.random.default_rng(14)
    X = rng.standard_normal((3_000, 8))
    y = ((X[:, 2] > 0) ^ (X[:, 5] > 0)).astype(int)
    S = pairwise_interaction_information(X, y)
    assert S.shape == (8, 8) and np.allclose(S, S.T) and np.all(np.diag(S) == 0)
    i, j = np.unravel_index(np.argmax(S), S.shape)
    assert {int(i), int(j)} == {2, 5}
    assert S[2, 5] > 0.3
    # Marginal MI misses the pair; the interaction-aware relevance finds it.
    rel = select_features_by_mutual_information(X, y)
    assert set(np.argsort(-np.maximum(rel, S.max(axis=1)))[:2]) == {2, 5}


def test_redundant_copies_have_negative_interaction_information():
    rng = np.random.default_rng(15)
    X = rng.standard_normal((2_000, 4))
    X[:, 3] = X[:, 0]
    y = (X[:, 0] > 0).astype(int)
    S = pairwise_interaction_information(X, y)
    assert S[0, 3] < -0.3
    assert abs(S[1, 2]) < 0.02  # independent noise pair


def test_matches_its_definition():
    from pymutualinfo.mutual_information import _mi_discrete
    from pymutualinfo.utils import discretize

    rng = np.random.default_rng(16)
    X = rng.standard_normal((1_500, 3))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    S = pairwise_interaction_information(X, y)
    codes = [discretize(X[:, i], "hybrid", n_bins="half_cbrt", max_categories=32) for i in range(3)]
    k1 = codes[1].max() + 1
    joint = _mi_discrete(codes[0] * k1 + codes[1], y, correction="auto") / 1_500
    rel0 = _mi_discrete(codes[0], y, correction="auto") / 1_500
    rel1 = _mi_discrete(codes[1], y, correction="auto") / 1_500
    assert np.isclose(S[0, 1], joint - rel0 - rel1)


def test_candidates_restrict_pairs_and_options_pass_through():
    rng = np.random.default_rng(17)
    X = rng.standard_normal((1_000, 6))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    S = pairwise_interaction_information(X, y, candidates=[0, 1, 4])
    assert S[0, 1] > 0.3
    assert np.all(S[2] == 0) and np.all(S[:, 3] == 0)
    S2 = pairwise_interaction_information(
        pd.DataFrame(X), pd.Series(y), binning="quantile", n_bins=4, bias_correction="shuffle_mean"
    )
    assert S2[0, 1] > 0.3


def test_continuous_target():
    rng = np.random.default_rng(18)
    X = rng.standard_normal((4_000, 4))
    y = X[:, 0] * X[:, 1] + 0.1 * rng.standard_normal(4_000)
    S = pairwise_interaction_information(X, y, target_type="continuous")
    i, j = np.unravel_index(np.argmax(S), S.shape)
    assert {int(i), int(j)} == {0, 1}
