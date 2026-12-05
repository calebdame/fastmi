"""Choice between the category and rank-bin views of integer columns."""

import numpy as np

from pymutualinfo import (
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)
from pymutualinfo.mutual_information import _column_views, _resolve_estimator_options


def _ordinal_and_nominal(n=3_000, seed=13):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    y = (z + rng.standard_normal(n) > 0).astype(int)
    # Ordinal: nearly unique integer amounts; binning their ranks keeps the signal.
    amounts = np.round(30_000 * np.exp(0.8 * z))
    # Nominal: 200 codes in arbitrary order; each code fixes P(y2 = 1).
    codes = rng.integers(0, 200, n).astype(float)
    y2 = (rng.random(n) < np.where(codes % 2 == 0, 0.8, 0.2)).astype(int)
    return amounts, y, codes, y2, rng


def test_integer_columns_use_the_better_of_category_and_rank_views():
    amounts, y, codes, y2, rng = _ordinal_and_nominal()
    assert select_features_by_mutual_information(amounts[:, None], y)[0] > 0.15
    assert select_features_by_mutual_information(codes[:, None], y2)[0] > 0.12
    # An explicit discrete_features turns the choice off: unlisted integer
    # columns are binned, which mixes the nominal codes.
    binned = select_features_by_mutual_information(codes[:, None], y2, discrete_features=False)
    assert binned[0] < 0.05
    listed = select_features_by_mutual_information(codes[:, None], y2, discrete_features=[0])
    assert listed[0] > 0.12


def test_views_are_chosen_per_column():
    amounts, y, codes, y2, _ = _ordinal_and_nominal()
    X = np.column_stack([amounts, codes])
    kwargs, correction = _resolve_estimator_options(None, None, None)
    views = _column_views(X, X, None, None, kwargs, correction, target_codes=y)
    assert views[0]["max_categories"] == 0  # ordinal amounts: rank bins
    views = _column_views(X, X, None, None, kwargs, correction, target_codes=y2)
    assert views[1] == {"method": "none"}  # nominal codes: categories


def test_rankers_and_pairwise_mi_apply_the_same_choice():
    _, _, codes, y2, rng = _ordinal_and_nominal()
    X = np.column_stack([codes, rng.standard_normal(codes.size)])
    assert select_features_by_mrmr(X, y2)[0] == 0
    assert select_features_by_cmim(X, y2)[0] == 0
    # Without a target the view pair is chosen per pair.
    pair = pairwise_mutual_information(np.column_stack([codes, codes % 2]))
    assert pair[0, 1] > 0.6


def test_small_and_fd_integer_columns_are_unaffected():
    rng = np.random.default_rng(18)
    day = rng.integers(0, 7, 2_000).astype(float)  # <= 32 levels: categories
    y = (day == 3).astype(int)
    kwargs, correction = _resolve_estimator_options(None, None, None)
    assert _column_views(day[:, None], day[:, None], None, None, kwargs, correction, y)[0] == kwargs
    # The legacy FD rule never bins integer columns, so there is nothing to choose.
    kwargs, correction = _resolve_estimator_options("fd", None, "shuffle")
    ids = rng.permutation(2_000).astype(float)[:, None]
    assert _column_views(ids, ids, None, None, kwargs, correction, y)[0] == kwargs


def test_integer_views_need_a_sparse_safe_correction():
    rng = np.random.default_rng(17)
    n = 2_000
    y = (rng.standard_normal(n) > 0).astype(int)
    noise_ids = rng.permutation(n).astype(float)[:, None]
    for correction in ("miller_madow", "none", "grassberger"):
        # The raw view of near-unique IDs would look like ~log 2 nats under these.
        score = select_features_by_mutual_information(noise_ids, y, bias_correction=correction)
        assert score[0] < 0.05
