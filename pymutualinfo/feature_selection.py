"""Feature selection algorithms using mutual information."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

import multiprocessing
import multiprocessing.pool

from joblib import Parallel, delayed

from .mutual_information import (
    _encode_target,
    _mi_discrete,
    _prepare_inputs,
    _binning_for,
    _column_views,
    _resolve_estimator_options,
    _resolve_n_jobs,
    _route_pairwise_mi,
)
from .utils import discretize_with_missing


def _encode_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Encode two discrete arrays into a single joint variable.

    Values are factorised first so the encoding is injective for any labels,
    including negative integers and non-integer floats.
    """
    _, a_idx = np.unique(a, return_inverse=True)
    uniq_b, b_idx = np.unique(b, return_inverse=True)
    return a_idx.reshape(-1).astype(np.int64) * len(uniq_b) + b_idx.reshape(-1)


def _cmi_counts(
    feature: np.ndarray, joint_target_feature: np.ndarray, correction: str = "shuffle"
) -> float:
    """Return the unnormalised bias-corrected MI between a feature and (Y, X_s)."""
    return _mi_discrete(feature, joint_target_feature, correction=correction)


def select_features_by_cmim(
    features: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray,
    *,
    target_type: str | None = None,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    backend: str = "multiprocessing",
    return_scores: bool = False,
    min_relevance: float | None = None,
    min_redundancy: float | None = None,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
    """Rank features using the Conditional Mutual Information Maximisation (CMIM) criterion.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Feature matrix of shape ``(n_samples, n_features)``.
    target : pandas.Series or numpy.ndarray
        Target vector of shape ``(n_samples,)``.
    return_scores : bool, optional
        If ``True``, also return intermediate MI quantities used during ranking.
    min_relevance : float, optional
        Minimum mutual information with the target required for a feature to be
        considered.  Features below this threshold are removed before ranking.
    min_redundancy : float, optional
        Minimum maximum pairwise mutual information with other features required
        for a feature to remain.  Features that are largely independent from all
        others can be pruned by setting this threshold.
    binning, n_bins, bias_correction, discrete_features : optional
        Estimator options, as in
        :func:`pymutualinfo.select_features_by_mutual_information`.

    Returns
    -------
    ranking : numpy.ndarray
        Indices of features ordered from most to least informative.  Features
        removed by ``min_relevance`` or ``min_redundancy`` thresholds do not
        appear in this array.
    relevance : numpy.ndarray, optional
        Only returned when ``return_scores=True``. Mutual information between
        each feature and the target ``(n_features,)``.
    redundancy : numpy.ndarray, optional
        Only returned when ``return_scores=True``. Symmetric matrix of pairwise
        mutual information between features ``(n_features, n_features)``.
    """

    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)

    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    if verbose:
        print("Calculating MI matrix with target included:")

    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    combined = np.column_stack([features_array, target_codes])
    col_binning = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, correction, target_codes
    )
    full_matrix = _route_pairwise_mi(
        combined,
        n_jobs,
        verbose,
        backend,
        binning=col_binning,
        correction=correction,
        discrete_columns=[features_array.shape[1]],
    )

    n_features = features_array.shape[1]
    relevance = full_matrix[:n_features, n_features]
    redundancy = full_matrix[:n_features, :n_features]

    keep_mask = np.ones(n_features, dtype=bool)
    if min_relevance is not None:
        keep_mask &= relevance >= min_relevance
    if min_redundancy is not None:
        keep_mask &= redundancy.max(axis=1) >= min_redundancy

    disc_features = np.empty_like(features_array)
    for i in range(n_features):
        disc_features[:, i] = discretize_with_missing(
            features_array[:, i], **_binning_for(col_binning, i)
        )
    disc_target = target_codes
    n_samples = features_array.shape[0]

    combined_target_feature = []
    for i in range(n_features):
        enc = _encode_pair(disc_target, disc_features[:, i])
        combined_target_feature.append(enc)

    # CMIM score: I(X;Y) before anything is selected, then
    # min_{s in selected} I(X;Y|X_s) with I(X;Y|X_s) = I(X;(Y,X_s)) - I(X;X_s).
    # Each round only the conditional MI against the newest selected feature
    # is new, so the running minimum is updated incrementally (O(p*k) MI
    # evaluations instead of O(p*k^2)).
    selected: list[int] = []
    remaining = set(np.where(keep_mask)[0].tolist())
    cmim = relevance.astype(np.float64).copy()

    def _update(last: int, candidates: list[int], cmis: list[float]) -> None:
        for idx, raw in zip(candidates, cmis):
            value = raw / n_samples - redundancy[idx, last]
            cmim[idx] = value if len(selected) == 1 else min(cmim[idx], value)

    def _tasks(last: int, candidates: list[int]):
        return [
            (disc_features[:, idx], combined_target_feature[last], correction)
            for idx in candidates
        ]

    if n_jobs == 1:
        def run(tasks):
            return [_cmi_counts(*t) for t in tasks]
        pool_ctx = None
    elif backend == "multiprocessing":
        pool_ctx = multiprocessing.Pool(n_jobs)
        def run(tasks):
            return pool_ctx.starmap(_cmi_counts, tasks)
    elif backend == "joblib":
        pool_ctx = Parallel(n_jobs=n_jobs)
        def run(tasks):
            return pool_ctx(delayed(_cmi_counts)(*t) for t in tasks)
    else:
        raise ValueError("backend must be 'multiprocessing' or 'joblib'")

    try:
        while remaining:
            remaining_list = list(remaining)
            if selected:
                last = selected[-1]
                _update(last, remaining_list, run(_tasks(last, remaining_list)))
            best_pos = int(np.argmax([cmim[idx] for idx in remaining_list]))
            best_idx = remaining_list[best_pos]
            selected.append(best_idx)
            remaining.remove(best_idx)
    finally:
        if isinstance(pool_ctx, multiprocessing.pool.Pool):
            pool_ctx.terminate()

    ranking = np.array(selected)
    if return_scores:
        return ranking, np.maximum(relevance, 0.0), np.maximum(redundancy, 0.0)
    return ranking


def select_features_by_jmi(
    features: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray,
    *,
    target_type: str | None = None,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    backend: str = "multiprocessing",
    return_scores: bool = False,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
) -> Tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Rank features using the Joint Mutual Information (JMI) criterion.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Feature matrix of shape ``(n_samples, n_features)``.
    target : pandas.Series or numpy.ndarray
        Target vector of shape ``(n_samples,)``.
    return_scores : bool, optional
        If ``True``, also return the cumulative JMI score for each feature.
    binning, n_bins, bias_correction, discrete_features : optional
        Estimator options, as in
        :func:`pymutualinfo.select_features_by_mutual_information`.

    Returns
    -------
    ranking : numpy.ndarray
        Indices of features ordered from most to least informative
        ``(n_features,)``.
    scores : numpy.ndarray, optional
        Only returned when ``return_scores=True``. Final JMI score assigned to
        each feature ``(n_features,)``.
    """

    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)

    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    if verbose:
        print("Calculating MI matrix with target included:")

    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    combined = np.column_stack([features_array, target_codes])
    col_binning = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, correction, target_codes
    )
    full_matrix = _route_pairwise_mi(
        combined,
        n_jobs,
        verbose,
        backend,
        binning=col_binning,
        correction=correction,
        discrete_columns=[features_array.shape[1]],
    )

    n_features = features_array.shape[1]
    relevance = full_matrix[:n_features, n_features]

    disc_features = np.empty_like(features_array)
    for i in range(n_features):
        disc_features[:, i] = discretize_with_missing(
            features_array[:, i], **_binning_for(col_binning, i)
        )
    disc_target = target_codes
    n_samples = features_array.shape[0]

    # Factorise every column once; the joint code of a pair is then a single
    # multiply-add (identical to _encode_pair, without two np.unique calls).
    codes = []
    n_levels = []
    for i in range(n_features):
        uniq, idx = np.unique(disc_features[:, i], return_inverse=True)
        codes.append(idx.reshape(-1).astype(np.int64))
        n_levels.append(len(uniq))

    joint_matrix = np.zeros((n_features, n_features))
    for i in range(n_features):
        for j in range(i + 1, n_features):
            pair = codes[i] * n_levels[j] + codes[j]
            mi = _mi_discrete(pair, disc_target, correction=correction)
            joint_matrix[i, j] = joint_matrix[j, i] = mi / n_samples

    scores = relevance.copy()
    selected: list[int] = []
    remaining = set(range(n_features))
    while remaining:
        best_idx = max(remaining, key=lambda idx: scores[idx])
        selected.append(best_idx)
        remaining.remove(best_idx)
        for idx in remaining:
            scores[idx] += joint_matrix[idx, best_idx]

    ranking = np.array(selected)
    if return_scores:
        return ranking, scores
    return ranking


def pairwise_interaction_information(
    features: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray,
    *,
    target_type: str | None = None,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    candidates: np.ndarray | list[int] | None = None,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
) -> np.ndarray:
    """Interaction information of every feature pair with the target.

    ``S[i, j] = I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)``, in nats. Positive values
    mean the pair carries information that neither feature carries alone
    (synergy, as in XOR); negative values mean the pair is redundant. Pure
    interactions are invisible to MI ranking, mRMR, CMIM and JMI, which all start
    from ``I(X_i; Y)``; ``np.maximum(relevance, S.max(axis=1))`` is a simple
    interaction-aware relevance.

    Parameters
    ----------
    candidates : array of column indices, optional
        Only pairs within these columns are scored (others are 0). All pairs
        cost ``p * (p - 1) / 2`` joint MI evaluations.
    Other parameters are as in
    :func:`pymutualinfo.select_features_by_mutual_information`.

    Returns
    -------
    numpy.ndarray
        Symmetric ``(n_features, n_features)`` matrix with a zero diagonal.
    """
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)
    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )
    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    views = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, correction, target_codes
    )
    n_samples, n_features = features_array.shape
    cols = (
        np.arange(n_features)
        if candidates is None
        else np.unique(np.asarray(candidates, dtype=np.int64))
    )
    codes, n_levels, relevance = {}, {}, {}
    for i in cols:
        disc = discretize_with_missing(features_array[:, i], **_binning_for(views, int(i)))
        uniq, idx = np.unique(disc, return_inverse=True)
        codes[i] = idx.reshape(-1).astype(np.int64)
        n_levels[i] = len(uniq)
        relevance[i] = _mi_discrete(codes[i], target_codes, correction=correction) / n_samples
    out = np.zeros((n_features, n_features))
    for a, i in enumerate(cols):
        for j in cols[a + 1 :]:
            pair = codes[i] * n_levels[j] + codes[j]
            joint = _mi_discrete(pair, target_codes, correction=correction) / n_samples
            out[i, j] = out[j, i] = joint - relevance[i] - relevance[j]
    return out
