"""Mutual information utilities."""

from __future__ import annotations

import multiprocessing
import warnings
from collections import Counter
from typing import Iterable, Tuple, Dict

import numpy as np
import pandas as pd
from joblib import cpu_count, Parallel, delayed
from tqdm import tqdm

from .encoding import encode_features
from .utils import discretize, discretize_with_missing


_VALID_TARGET_TYPES = frozenset({"binary", "classification", "continuous", "regression"})

#: Defaults used when ``binning``, ``n_bins`` or ``bias_correction`` is ``None``.
DEFAULT_BINNING = "hybrid"
DEFAULT_N_BINS: int | str | None = "half_cbrt"
DEFAULT_BIAS_CORRECTION = "auto"
#: Integer-valued columns with at most this many distinct values are used as
#: categories by every rule except ``"fd"`` (which never bins integer columns).
DEFAULT_MAX_CATEGORIES = 32


def _resolve_estimator_options(
    binning: str | None, n_bins: int | str | None, bias_correction: str | None
) -> tuple[dict, str]:
    """Validate the estimator options; return ``(discretize kwargs, correction)``."""
    from .binning import METHODS, resolve_n_bins

    method = DEFAULT_BINNING if binning is None else binning
    if method not in METHODS:
        raise ValueError(f"binning must be one of {METHODS}")
    if n_bins is None:
        n_bins = DEFAULT_N_BINS if binning is None else None
    if n_bins is not None:
        resolve_n_bins(1000, n_bins)  # validates
    correction = DEFAULT_BIAS_CORRECTION if bias_correction is None else bias_correction
    if correction not in BIAS_CORRECTIONS:
        raise ValueError(f"bias_correction must be one of {BIAS_CORRECTIONS}")
    kwargs = {"method": method}
    if n_bins is not None:
        kwargs["n_bins"] = n_bins
    if method not in {"fd", "none"}:
        kwargs["max_categories"] = DEFAULT_MAX_CATEGORIES
    return kwargs, correction


_CATEGORICAL = {"method": "none"}


def _discrete_mask(
    features: pd.DataFrame | np.ndarray,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None,
    encoding: str | None,
) -> np.ndarray:
    """Boolean mask of the columns to use as categories (never binned).

    ``None`` or ``"auto"`` selects the non-numeric columns that *encoding*
    turns into codes; ``True``/``False`` select all or none; otherwise an
    array of column indices or a boolean mask.
    """
    n_cols = int(np.shape(features)[1]) if np.ndim(features) == 2 else 0
    if discrete_features is None or (
        isinstance(discrete_features, str) and discrete_features == "auto"
    ):
        mask = np.zeros(n_cols, dtype=bool)
        if encoding is not None and n_cols:
            frame = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
            frame = frame.infer_objects()
            non_numeric = set(frame.select_dtypes(exclude=["number", "bool"]).columns)
            mask = np.array([c in non_numeric for c in frame.columns], dtype=bool)
        return mask
    if isinstance(discrete_features, (bool, np.bool_)):
        return np.full(n_cols, bool(discrete_features))
    arr = np.asarray(discrete_features)
    if arr.dtype == bool:
        if arr.shape != (n_cols,):
            raise ValueError("a boolean discrete_features mask needs one entry per column")
        return arr.copy()
    mask = np.zeros(n_cols, dtype=bool)
    try:
        mask[arr.astype(np.int64)] = True
    except (IndexError, ValueError):
        raise ValueError("discrete_features must hold valid column indices") from None
    return mask


#: Corrections that stay close to unbiased on the very sparse table of a raw
#: high-cardinality column. With the others (Miller-Madow, entropy-based or
#: none) the raw view of a near-unique column looks highly informative, so
#: the integer-view choice is only made with these.
_SPARSE_SAFE_CORRECTIONS = frozenset({"auto", "shuffle", "shuffle_mean", "expected"})


def _is_ambiguous_integer(column: np.ndarray, bin_kwargs: dict) -> bool:
    """Integer column that the rule would bin although it may be nominal."""
    if bin_kwargs.get("method") in {None, "fd", "none"}:
        return False
    values = column[~np.isnan(column)]
    if values.size == 0 or not np.array_equal(values, np.round(values)):
        return False
    limit = bin_kwargs.get("max_categories", DEFAULT_MAX_CATEGORIES)
    return limit is not None and len(np.unique(values)) > limit


def _column_views(
    features_array: np.ndarray,
    features: pd.DataFrame | np.ndarray,
    discrete_features,
    encoding: str | None,
    bin_kwargs: dict,
    correction: str,
    target_codes: np.ndarray | None = None,
) -> list:
    """Per-column discretize options.

    Columns selected by *discrete_features* are categories. With the default
    ``discrete_features="auto"``, an integer column with more distinct values
    than ``max_categories`` may be ordinal (counts, amounts) or nominal (codes,
    IDs): binning its ranks helps the first and destroys the second. Both views
    are lower bounds of the same MI, so the one with the larger bias-corrected MI
    with the target is used. Without a target (pairwise MI) the choice is made per
    pair. The choice needs a correction that handles sparse tables (``auto`` or a
    permutation correction); with the others such columns are binned.
    """
    mask = _discrete_mask(features, discrete_features, encoding)
    explicit = not (
        discrete_features is None
        or (isinstance(discrete_features, str) and discrete_features == "auto")
    )
    views: list = []
    binned = dict(bin_kwargs, max_categories=0)
    for i in range(features_array.shape[1]):
        if mask[i]:
            views.append(_CATEGORICAL)
        elif (
            not explicit
            and correction in _SPARSE_SAFE_CORRECTIONS
            and _is_ambiguous_integer(features_array[:, i], bin_kwargs)
        ):
            if target_codes is None:
                views.append({"views": [binned, _CATEGORICAL]})
            else:
                col = features_array[:, i]
                scores = [
                    _mi_discrete(
                        discretize_with_missing(col, **view), target_codes, correction=correction
                    )
                    for view in (binned, _CATEGORICAL)
                ]
                views.append(_CATEGORICAL if scores[1] > scores[0] else binned)
        else:
            views.append(bin_kwargs)
    return views


def _binning_for(binning: dict | list | None, i: int) -> dict:
    """Options for column *i* from a shared dict or a per-column list."""
    if isinstance(binning, list):
        return binning[i] or {}
    return binning or {}


def _resolve_n_jobs(n_jobs: int | None) -> int:
    """Validate *n_jobs*; ``None`` means 1 and ``-1`` means half the CPUs."""
    n_jobs = n_jobs or 1
    if n_jobs == -1:
        return max(1, cpu_count() // 2)
    if not isinstance(n_jobs, (int, np.integer)) or isinstance(n_jobs, bool) or n_jobs < 1:
        raise ValueError(
            f"n_jobs must be -1 or a positive integer up to {cpu_count()}"
        )
    return int(n_jobs)


def _sample_indices(
    n_rows: int,
    n_samples: int,
    random_state: int | np.random.Generator | np.random.RandomState | None,
) -> np.ndarray:
    """Draw *n_samples* row indices without replacement.

    ``None`` uses the global NumPy random state (as before ``random_state``
    existed); an int seeds a fresh generator; a ``Generator`` or
    ``RandomState`` is used directly.
    """
    from sklearn.utils import check_random_state

    if isinstance(random_state, np.random.Generator):
        return random_state.choice(n_rows, size=n_samples, replace=False)
    return check_random_state(random_state).choice(n_rows, size=n_samples, replace=False)


def _prepare_inputs(
    features: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray | None,
    *,
    target_type: str | None,
    sample: float,
    encoding: str | None,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Validate and preprocess feature and target arrays."""

    if not isinstance(features, (pd.DataFrame, np.ndarray)):
        raise TypeError("features must be a pandas DataFrame or numpy.ndarray")

    features_copy = features

    if target is not None:
        if not isinstance(target, (pd.Series, np.ndarray)):
            raise TypeError("target must be a pandas Series or numpy.ndarray")
        if len(features) != len(target):
            raise ValueError(
                "features and target must have the same number of rows"
            )
        target_copy = target.to_numpy() if isinstance(target, pd.Series) else target
    else:
        target_copy = None

    target_type = target_type or "binary"
    if target_type not in _VALID_TARGET_TYPES:
        raise ValueError(f"target_type must be one of {sorted(_VALID_TARGET_TYPES)}")

    if np.ndim(features) != 2:
        raise ValueError("features must be 2-dimensional (n_samples, n_features)")

    if target_copy is not None and pd.isna(target_copy).any():
        raise ValueError("target contains missing values")

    if (
        target_copy is not None
        and target_type in {"binary", "classification"}
        and np.issubdtype(np.asarray(target_copy).dtype, np.floating)
        and not np.array_equal(target_copy, np.round(target_copy))
    ):
        warnings.warn(
            f"target has non-integer float values but target_type={target_type!r}; "
            "each distinct value is treated as a class. Pass "
            "target_type='continuous' for a continuous target.",
            UserWarning,
            stacklevel=3,
        )

    if not (0.0 < sample <= 1.0):
        raise ValueError("sample must be within (0, 1]")

    if sample < 1.0:
        n_samples = int(len(features_copy) * sample)
        idx = _sample_indices(len(features_copy), n_samples, random_state)
        if isinstance(features_copy, pd.DataFrame):
            features_copy = features_copy.iloc[idx]
        else:
            features_copy = features_copy[idx]
        if target_copy is not None:
            target_copy = target_copy[idx]

    if encoding is not None:
        features_copy = features_copy.copy()
        features_copy, _ = encode_features(features_copy, encoding)

    features_array = np.asarray(features_copy, dtype=np.float64, order="C")
    inf_mask = np.isinf(features_array)
    if inf_mask.any():
        cols = np.flatnonzero(inf_mask.any(axis=0)).tolist()
        warnings.warn(
            f"features contain +/-inf in columns {cols}; these values are treated "
            "as missing (grouped with NaN as one extra category).",
            UserWarning,
            stacklevel=3,
        )
        # np.where copies, so the caller's array is never modified.
        features_array = np.where(inf_mask, np.nan, features_array)
    if features_array.shape[0] == 0:
        raise ValueError(
            "no rows to compute mutual information on (empty input or sample too small)"
        )
    target_array = (
        target_copy.ravel() if target_copy is not None else None
    )

    return features_array, target_array, target_type

def _encode_target(
    target: np.ndarray, target_type: str, binning: dict | None = None
) -> np.ndarray:
    """Return integer category codes (as float64) for *target*.

    Discrete targets (``"binary"``/``"classification"``) are factorised as-is,
    so string and categorical labels are supported and classes are never
    binned. Continuous targets are discretised first.
    """
    if target_type in {"continuous", "regression"}:
        target = discretize(np.asarray(target, dtype=np.float64), **(binning or {}))
    _, codes = np.unique(target, return_inverse=True)
    return codes.reshape(-1).astype(np.float64)


def _factorize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.unique(values, return_inverse=True)``, in O(n) for small-range integers."""
    values = np.asarray(values)
    if values.size and values.dtype.kind in "iu":
        lo = int(values.min())
        span = int(values.max()) - lo + 1
        if span <= max(4 * values.size, 1 << 16):
            shifted = values - lo
            present = np.bincount(shifted, minlength=span) > 0
            uniq = np.flatnonzero(present) + lo
            mapping = np.cumsum(present) - 1
            return uniq.astype(values.dtype), mapping[shifted]
    uniq, inv = np.unique(values, return_inverse=True)
    return uniq, inv.reshape(-1)


def _mi_discrete_counter(
    feature: np.ndarray,
    target: np.ndarray,
    *,
    precomputed_log_prob_target: Dict[int | float, float] | None = None,
) -> float:
    """Return the bias-corrected MI between two discrete arrays using Counters."""

    def calc_mi(
        joint_counts: Counter[Tuple[int | float, int | float]],
        log_prob_feature: Dict[int | float, float],
        log_prob_target: Dict[int | float, float],
    ) -> float:
        return sum(
            count * (np.log(count) - log_prob_feature[x] - log_prob_target[y])
            for (x, y), count in joint_counts.items()
        )

    joint_original = Counter(zip(feature, target))
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(target)
    joint_shuffled = Counter(zip(feature, shuffled))

    log_prob_feature = {x: np.log(c) for x, c in Counter(feature).items()}
    log_prob_target = (
        {y: np.log(c) for y, c in Counter(target).items()}
        if precomputed_log_prob_target is None
        else precomputed_log_prob_target
    )

    mi = calc_mi(joint_original, log_prob_feature, log_prob_target)
    bias = calc_mi(joint_shuffled, log_prob_feature, log_prob_target)
    return mi - bias


BIAS_CORRECTIONS = (
    "shuffle",
    "auto",
    "none",
    "miller_madow",
    "shuffle_mean",
    "expected",
    "grassberger",
    "chao_shen",
    "jackknife",
)

#: How ``bias_correction="auto"`` combines Miller-Madow and the permutation mean:
#: ``"blend:a:b"`` uses the permutation mean up to ``a`` rows per occupied cell,
#: Miller-Madow from ``b`` on, and a linear mix in between; ``"occupied:t"``
#: switches at ``t`` rows per occupied cell and ``"cells:t"`` at ``t`` rows per
#: cell of the full ``k_x x k_y`` table.
AUTO_RULE = "blend:3:8"


def _grassberger_g(counts: np.ndarray) -> np.ndarray:
    """Grassberger (2003) G(n) = psi(n) + (-1)^n / 2 * (psi((n+1)/2) - psi(n/2))."""
    from scipy.special import digamma

    c = counts.astype(np.float64)
    sign = np.where(counts % 2 == 0, 1.0, -1.0)
    return digamma(c) + 0.5 * sign * (digamma((c + 1.0) / 2.0) - digamma(c / 2.0))


def _entropy_grassberger(counts: np.ndarray, n: int) -> float:
    return float(np.log(n) - np.sum(counts * _grassberger_g(counts)) / n)


def _entropy_chao_shen(counts: np.ndarray, n: int) -> float:
    """Coverage-adjusted (Chao-Shen 2003) entropy estimate."""
    f1 = int(np.count_nonzero(counts == 1))
    if f1 == n:
        f1 = n - 1
    coverage = 1.0 - f1 / n
    pa = coverage * counts / n
    la = 1.0 - (1.0 - pa) ** n
    return float(-np.sum(pa * np.log(pa) / la))


def _entropy_jackknife(counts: np.ndarray, n: int) -> float:
    """Delete-one jackknife of the plug-in entropy, in closed form from counts.

    Removing one row from a cell with count ``c`` gives the entropy
    ``log(n-1) - (S - c log c + (c-1) log(c-1)) / (n-1)`` with
    ``S = sum c log c``; the jackknife averages those over all rows.
    """
    c = counts.astype(np.float64)
    c = c[c > 0]
    if n < 2:
        return 0.0
    clogc = c * np.log(c)
    s = clogc.sum()
    h = np.log(n) - s / n
    cm1 = c - 1.0
    cm1logcm1 = np.where(cm1 > 0, cm1 * np.log(np.where(cm1 > 0, cm1, 1.0)), 0.0)
    h_minus = np.log(n - 1) - (s - clogc + cm1logcm1) / (n - 1)
    h_dot = float(np.sum(c * h_minus) / n)
    return float(n * h - (n - 1) * h_dot)


def _mi_discrete_vectorized(
    feature: np.ndarray,
    target: np.ndarray,
    *,
    precomputed_log_prob_target: Dict[int | float, float] | None = None,
    correction: str = "shuffle",
    n_shuffles: int = 10,
) -> float:
    """Return ``n`` times the bias-corrected MI (nats) of two discrete arrays.

    *correction* selects the bias correction:

    ``"shuffle"`` (default)
        Subtract the plug-in MI of one fixed-seed permutation of the target.
    ``"none"``
        Plug-in (maximum-likelihood) MI.
    ``"miller_madow"``
        Subtract ``(m_xy - m_x - m_y + 1) / (2n)``, the first-order bias with
        ``m`` the numbers of occupied cells (deterministic, no extra variance).
    ``"shuffle_mean"``
        Subtract the mean plug-in MI of *n_shuffles* fixed-seed permutations.
    ``"auto"``
        ``"miller_madow"`` when the joint table is well filled (at least 8
        rows per occupied cell), ``"shuffle_mean"`` when it is sparse (at most
        3), and a linear blend of the two in between (see :data:`AUTO_RULE`).
        The first-order Miller-Madow term under-corrects sparse tables, where
        the permutation mean stays close to unbiased; blending avoids a jump at
        a single threshold. The number of permutations shrinks with their
        weight in the blend.
    ``"expected"``
        Subtract the exact expectation of the plug-in MI under random
        permutation (the EMI of adjusted mutual information).
    ``"grassberger"`` / ``"chao_shen"`` / ``"jackknife"``
        ``H(X) + H(Y) - H(X, Y)`` with the Grassberger (2003), Chao-Shen
        (2003) or delete-one jackknife entropy estimators.
    """
    if correction not in BIAS_CORRECTIONS:
        raise ValueError(f"correction must be one of {BIAS_CORRECTIONS}")

    uniq_f, f_idx = _factorize(feature)
    uniq_t, t_idx = _factorize(target)
    f_idx = f_idx.reshape(-1)
    t_idx = t_idx.reshape(-1)
    n_t = len(uniq_t)
    n = f_idx.size

    count_f = np.bincount(f_idx)
    log_prob_feature = np.log(count_f)

    if precomputed_log_prob_target is None:
        count_t = np.bincount(t_idx, minlength=n_t)
        log_prob_target = np.log(count_t)
    else:
        log_prob_target = np.array([precomputed_log_prob_target[v] for v in uniq_t])
        count_t = np.rint(np.exp(log_prob_target)).astype(np.int64)

    f_offset = f_idx.astype(np.int64) * n_t
    dense = len(uniq_f) * n_t <= max(4 * f_idx.size, 1 << 16)

    def joint_counts(t_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        codes = f_offset + t_codes
        if dense:
            # O(n + k_f * k_t); exact same counts as a 2-D histogram.
            joint = np.bincount(codes, minlength=len(uniq_f) * n_t)
            cells = np.flatnonzero(joint)
            return cells, joint[cells]
        # Sparse path avoids a dense k_f x k_t table when both variables
        # have many distinct values (e.g. integer IDs).
        return np.unique(codes, return_counts=True)

    def calc_mi(t_codes: np.ndarray) -> float:
        # sum c * log(c / (c_x c_y)) = n * MI - n * log(n)
        cells, counts = joint_counts(t_codes)
        rows, cols = np.divmod(cells, n_t)
        return np.sum(
            counts
            * (
                np.log(counts)
                - log_prob_feature[rows]
                - log_prob_target[cols]
            )
        )

    if correction == "shuffle":
        rng = np.random.default_rng(0)
        shuffled = rng.permutation(t_idx)
        return calc_mi(t_idx) - calc_mi(shuffled)

    plugin = calc_mi(t_idx) + n * np.log(n)
    if correction == "none":
        return plugin
    if correction == "auto":
        kind, *params = AUTO_RULE.split(":")
        m_xy = len(joint_counts(t_idx)[0])
        if kind == "blend":
            lo, hi = (float(v) for v in params)
            weight = min(1.0, max(0.0, (n / m_xy - lo) / (hi - lo)))
        else:
            cells = m_xy if kind == "occupied" else len(uniq_f) * n_t
            weight = 1.0 if n >= float(params[0]) * cells else 0.0
        m_x = int(np.count_nonzero(count_f))
        m_y = int(np.count_nonzero(count_t))
        mm = plugin - 0.5 * (m_xy - m_x - m_y + 1)
        if weight >= 1.0:
            return mm
        # The permutation term only carries weight 1 - w, so its noise matters
        # less as the table fills up; scale the number of permutations with it.
        n_perm = max(1, int(np.ceil(n_shuffles * (1.0 - weight))))
        rng = np.random.default_rng(0)
        null = np.mean([calc_mi(rng.permutation(t_idx)) for _ in range(n_perm)])
        sm = plugin - (null + n * np.log(n))
        return weight * mm + (1.0 - weight) * sm
    if correction == "miller_madow":
        m_xy = len(joint_counts(t_idx)[0])
        m_x = int(np.count_nonzero(count_f))
        m_y = int(np.count_nonzero(count_t))
        return plugin - 0.5 * (m_xy - m_x - m_y + 1)
    if correction == "shuffle_mean":
        rng = np.random.default_rng(0)
        null = np.mean([calc_mi(rng.permutation(t_idx)) for _ in range(n_shuffles)])
        return plugin - (null + n * np.log(n))
    if correction == "expected":
        from scipy.sparse import coo_matrix
        from sklearn.metrics.cluster._expected_mutual_info_fast import (
            expected_mutual_information,
        )

        cells, counts = joint_counts(t_idx)
        rows, cols = np.divmod(cells, n_t)
        contingency = coo_matrix(
            (counts, (rows, cols)), shape=(len(uniq_f), n_t)
        ).tocsr()
        return plugin - n * float(expected_mutual_information(contingency, n))

    cells, counts = joint_counts(t_idx)
    entropy = {
        "grassberger": _entropy_grassberger,
        "chao_shen": _entropy_chao_shen,
        "jackknife": _entropy_jackknife,
    }[correction]
    return n * (
        entropy(count_f, n) + entropy(count_t[count_t > 0], n) - entropy(counts, n)
    )

# Default implementation uses the faster vectorized approach
_mi_discrete = _mi_discrete_vectorized


def _mi_with_mask(
    feature: np.ndarray,
    target: np.ndarray,
    disc_target: np.ndarray,
    target_type: str,
    disc_feature: np.ndarray | None = None,
    binning: dict | None = None,
    correction: str = "shuffle",
) -> float:
    """Compute MI between a feature and the target while handling NaNs.

    *disc_feature* may hold ``discretize(feature)`` precomputed by the caller;
    it is only used when *feature* has no missing values.
    """

    std = np.nanstd(feature)
    if np.isnan(std) or std == 0:
        return 0.0

    mask = np.isnan(feature)
    if mask.any():
        # Integer codes instead of concatenating a "NaN" string label (which
        # forced a slow string array). Row order is unchanged, so the
        # bias-correction shuffle sees exactly the same target sequence.
        _, observed_codes = np.unique(
            discretize(feature[~mask], **(binning or {})), return_inverse=True
        )
        feature_non_missing = observed_codes.reshape(-1)
        missing_code = feature_non_missing.max() + 1 if feature_non_missing.size else 0
        feature_missing = np.full(mask.sum(), missing_code)
        target_non_missing = (
            target[~mask]
            if target_type in {"binary", "classification"}
            else disc_target[~mask]
        )
        target_missing = (
            target[mask]
            if target_type in {"binary", "classification"}
            else disc_target[mask]
        )
        concat_feature = np.concatenate([feature_non_missing, feature_missing])
        concat_target = np.concatenate([target_non_missing, target_missing])
        return _mi_discrete(concat_feature, concat_target, correction=correction)

    processed_feature = (
        discretize(feature, **(binning or {})) if disc_feature is None else disc_feature
    )
    processed_target = (
        disc_target if target_type in {"continuous", "regression"} else target
    )
    return _mi_discrete(processed_feature, processed_target, correction=correction)


def _worker(
    args: Tuple[np.ndarray, np.ndarray, np.ndarray, str, dict | None, str],
) -> float:
    feature, target, disc_target, target_type, binning, correction = args
    return _mi_with_mask(
        feature, target, disc_target, target_type, binning=binning, correction=correction
    )


def _route_feature_selection(
    features: np.ndarray,
    target: np.ndarray,
    target_type: str,
    n_jobs: int,
    verbose: bool,
    backend: str,
    binning: dict | list | None = None,
    correction: str = "shuffle",
    target_binning: dict | None = None,
) -> np.ndarray:
    if target_binning is None:
        target_binning = binning if isinstance(binning, dict) else {}
    disc_target = (
        discretize(target, **target_binning)
        if target_type in {"continuous", "regression"}
        else target
    )

    if n_jobs != 1:
        args = [
            (
                features[:, i],
                target,
                disc_target,
                target_type,
                _binning_for(binning, i),
                correction,
            )
            for i in range(features.shape[1])
        ]
        if backend == "multiprocessing":
            with multiprocessing.Pool(n_jobs) as pool:
                if verbose:
                    results = list(
                        tqdm(
                            pool.imap(_worker, args),
                            total=features.shape[1],
                            position=0,
                            leave=True,
                        )
                    )
                else:
                    results = pool.map(_worker, args)
        elif backend == "joblib":
            tasks = (delayed(_worker)(arg) for arg in args)
            with Parallel(n_jobs=n_jobs) as parallel:
                if verbose:
                    results = parallel(
                        tqdm(tasks, total=len(args), position=0, leave=True)
                    )
                else:
                    results = parallel(list(tasks))
        else:
            raise ValueError("backend must be 'multiprocessing' or 'joblib'")
    else:
        iterator: Iterable[int] = (
            tqdm(range(features.shape[1]), position=0, leave=True)
            if verbose
            else range(features.shape[1])
        )
        results = [
            _mi_with_mask(
                features[:, i],
                target,
                disc_target,
                target_type,
                binning=_binning_for(binning, i),
                correction=correction,
            )
            for i in iterator
        ]

    return np.asarray(results) / features.shape[0]

def _pair_chunk(codes: np.ndarray, pairs, correction: str) -> list:
    """Unnormalised MI for each ``(i, j)`` pair of columns of *codes*."""
    return [
        (i, j, _mi_discrete(codes[:, i], codes[:, j], correction=correction))
        for i, j in pairs
    ]


_PAIR_STATE: dict = {}


def _init_pair_worker(codes: np.ndarray, correction: str) -> None:
    _PAIR_STATE["codes"] = codes
    _PAIR_STATE["correction"] = correction


def _pair_chunk_global(pairs) -> list:
    return _pair_chunk(_PAIR_STATE["codes"], pairs, _PAIR_STATE["correction"])

def _route_pairwise_mi(
    features: np.ndarray,
    n_jobs: int,
    verbose: bool,
    backend: str,
    binning: dict | list | None = None,
    correction: str = "shuffle",
    discrete_columns: Iterable[int] = (),
) -> np.ndarray:
    """Compute pairwise MI matrix using feature-to-feature tuples, similar to _route_feature_selection style.

    Columns listed in *discrete_columns* (such as encoded class labels) are used
    as categories and never binned.
    """
    n_features = features.shape[1]
    discrete_columns = set(discrete_columns)
    col_binning = [
        _CATEGORICAL if i in discrete_columns else _binning_for(binning, i)
        for i in range(n_features)
    ]
    # Columns with several candidate views (ambiguous integer columns without a
    # target) take, per pair, the view combination with the largest MI.
    alternatives = {
        i: [discretize_with_missing(features[:, i], **v) for v in col_binning[i]["views"]]
        for i in range(n_features)
        if "views" in col_binning[i]
    }
    for i in alternatives:
        col_binning[i] = col_binning[i]["views"][0]

    # Pre-discretize all features once.
    disc = np.empty_like(features)
    for i in range(n_features):
        disc[:, i] = discretize_with_missing(features[:, i], **col_binning[i])

    mi_matrix = np.zeros((n_features, n_features))

    # Integer codes of the discretised columns (missing values have their own
    # code), column-major so each column is contiguous. Workers get this matrix
    # once instead of four float columns per pair.
    codes = np.empty((features.shape[0], n_features), dtype=np.int32, order="F")
    for i in range(n_features):
        codes[:, i] = _factorize(disc[:, i])[1]
    pairs = [(i, j) for i in range(n_features) for j in range(i + 1, n_features)]

    if n_jobs != 1 and pairs:
        chunks = [list(c) for c in np.array_split(np.array(pairs), min(len(pairs), 4 * n_jobs))]
        chunks = [[tuple(map(int, ij)) for ij in c] for c in chunks if len(c)]
        if backend == "multiprocessing":
            with multiprocessing.Pool(
                n_jobs, initializer=_init_pair_worker, initargs=(codes, correction)
            ) as pool:
                iterator = pool.imap(_pair_chunk_global, chunks)
                if verbose:
                    iterator = tqdm(iterator, total=len(chunks), position=0, leave=True)
                results = [r for part in iterator for r in part]
        elif backend == "joblib":
            # joblib memory-maps the code matrix once for all tasks.
            tasks = [delayed(_pair_chunk)(codes, c, correction) for c in chunks]
            with Parallel(n_jobs=n_jobs) as parallel:
                parts = parallel(
                    tqdm(tasks, total=len(tasks), position=0, leave=True) if verbose else tasks
                )
            results = [r for part in parts for r in part]
        else:
            raise ValueError("backend must be 'multiprocessing' or 'joblib'")
    else:
        results = _pair_chunk(
            codes, tqdm(pairs, position=0, leave=True) if verbose else pairs, correction
        )
    for i, j, val in results:
        mi_matrix[i, j] = mi_matrix[j, i] = val / features.shape[0]

    for i, i_views in alternatives.items():
        for j in range(n_features):
            if j == i or (j in alternatives and j < i):
                continue
            j_views = alternatives.get(j, [disc[:, j]])
            best = max(
                _mi_discrete(a, b, correction=correction) for a in i_views for b in j_views
            )
            mi_matrix[i, j] = mi_matrix[j, i] = best / features.shape[0]

    return mi_matrix


def select_features_by_mutual_information(
    features: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray,
    *,
    target_type: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    backend: str = "multiprocessing",
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
) -> np.ndarray:
    """Compute MI scores between each feature and *target*.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Feature matrix.
    target : pandas.Series or numpy.ndarray
        Target vector.
    target_type : {{"binary", "classification", "continuous", "regression"}}, optional
        Type of *target*; defaults to ``"binary"``.
    n_jobs : int, optional
        Number of processes. Use ``-1`` for ``cpu_count() // 2``.
    verbose : bool, optional
        Display a progress bar.
    sample : float, optional
        Randomly sample this fraction of rows without replacement.
    random_state : int, numpy.random.Generator, numpy.random.RandomState or None
        Controls row sampling when ``sample < 1``. ``None`` uses the global
        NumPy random state.
    encoding : str, optional
        Encoding strategy for non-numeric columns.
    binning : str, optional
        Binning rule for numeric columns (see :func:`pymutualinfo.utils.discretize`);
        ``None`` uses :data:`DEFAULT_BINNING`.
    n_bins : int or str, optional
        Bin count for the equal-frequency and uniform rules: an int or a rule
        name from :data:`pymutualinfo.binning.BIN_COUNT_RULES`.
    bias_correction : str, optional
        Bias correction of the plug-in estimate, one of
        :data:`BIAS_CORRECTIONS`; ``None`` uses :data:`DEFAULT_BIAS_CORRECTION`.
    discrete_features : "auto", bool, array of indices or boolean mask, optional
        Columns whose values are categories and must never be binned (for
        example label-encoded IDs). ``None``/``"auto"`` selects the
        non-numeric columns encoded by *encoding*.

    Returns
    -------
    numpy.ndarray
        Mutual information scores for each feature.
    """
    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs)

    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)
    views = _column_views(
        features_array,
        features,
        discrete_features,
        encoding,
        bin_kwargs,
        correction,
        target_codes=_encode_target(flat_target, target_type, bin_kwargs),
    )
    scores = _route_feature_selection(
        features_array,
        flat_target,
        target_type,
        n_jobs,
        verbose,
        backend,
        binning=views,
        correction=correction,
        target_binning=bin_kwargs,
    )
    # The shuffle-corrected estimator can dip below zero for independent
    # variables; MI itself is non-negative, so report max(estimate, 0).
    return np.maximum(scores, 0.0)


def pairwise_mutual_information(
    features: pd.DataFrame | np.ndarray,
    *,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    backend: str = "multiprocessing",
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
) -> np.ndarray:
    """Return a symmetric matrix of MI scores between feature columns.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Feature matrix.
    sample : float, optional
        Randomly sample this fraction of rows without replacement.
    random_state : int, numpy.random.Generator, numpy.random.RandomState or None
        Controls row sampling when ``sample < 1``. ``None`` uses the global
        NumPy random state.
    encoding : str, optional
        Encoding strategy for non-numeric columns.
    n_jobs : int, optional
        Number of processes. Use ``-1`` for ``cpu_count() // 2``.
    verbose : bool, optional
        Display a progress bar.
    binning : str, optional
        Binning rule for numeric columns (see :func:`pymutualinfo.utils.discretize`);
        ``None`` uses :data:`DEFAULT_BINNING`.
    n_bins : int or str, optional
        Bin count for the equal-frequency and uniform rules: an int or a rule
        name from :data:`pymutualinfo.binning.BIN_COUNT_RULES`.
    bias_correction : str, optional
        Bias correction of the plug-in estimate, one of
        :data:`BIAS_CORRECTIONS`; ``None`` uses :data:`DEFAULT_BIAS_CORRECTION`.
    discrete_features : "auto", bool, array of indices or boolean mask, optional
        Columns whose values are categories and must never be binned (for
        example label-encoded IDs). ``None``/``"auto"`` selects the
        non-numeric columns encoded by *encoding*.
    """

    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)

    features_array, _, _ = _prepare_inputs(
        features,
        None,
        target_type=None,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    return np.maximum(
        _route_pairwise_mi(
            features_array,
            n_jobs,
            verbose,
            backend,
            binning=_column_views(
                features_array, features, discrete_features, encoding, bin_kwargs, correction
            ),
            correction=correction,
        ),
        0.0,
    )


def select_features_by_mrmr(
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
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
    """Rank features using the mRMR criterion.

    ``binning``, ``n_bins``, ``bias_correction`` and ``discrete_features`` are
    as in :func:`select_features_by_mutual_information`.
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
    views = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, correction, target_codes
    )
    full_matrix = _route_pairwise_mi(
        combined,
        n_jobs,
        verbose,
        backend,
        binning=views,
        correction=correction,
        discrete_columns=[features_array.shape[1]],
    )

    n_features = features_array.shape[1]
    relevance = full_matrix[:n_features, n_features]
    redundancy = full_matrix[:n_features, :n_features]
    selected: list[int] = []
    remaining = set(range(n_features))
    while remaining:
        best_idx = None
        best_score = -np.inf
        for idx in remaining:
            score = relevance[idx]
            if selected:
                score -= redundancy[idx, selected].mean()
            if score > best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)  # type: ignore[arg-type]
        remaining.remove(best_idx)  # type: ignore[arg-type]

    ranking = np.array(selected)

    if return_scores:
        return ranking, np.maximum(relevance, 0.0), np.maximum(redundancy, 0.0)
    return ranking
