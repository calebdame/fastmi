"""Binning rules for turning a numeric column into discrete labels.

Every rule maps a 1-D float array without NaNs to integer labels. The rules fall
into three families:

* Equal-width rules (``"fd"``, ``"scott"``, ``"sturges"``, ``"rice"``,
  ``"doane"``, ``"sqrt"``, ``"mad"``, ``"qn"``, ``"shimazaki"``, ``"knuth"``)
  pick a bin width from the data and cut ``[min, max]`` into equal intervals.
* Equal-frequency rules (``"quantile"``, ``"hybrid"``) cut the empirical
  distribution into bins holding about the same number of rows. They depend on
  the data only through its ranks, so the labels (and therefore every MI
  estimate) are unchanged by any strictly increasing transform of the column.
  ``"hybrid"`` additionally gives every heavy point mass (a value repeated at
  least ``n / n_bins`` times, such as the zero in zero-inflated data or the cap
  of censored data) a bin of its own.
* ``"uniform"`` cuts ``[min, max]`` into a fixed number of equal intervals.

The number of bins for the equal-frequency and uniform rules comes from
``n_bins``: an integer or one of the rules in :data:`BIN_COUNT_RULES`.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

EQUAL_WIDTH_METHODS = (
    "fd",
    "scott",
    "sturges",
    "rice",
    "doane",
    "sqrt",
    "mad",
    "qn",
    "shimazaki",
    "knuth",
)
EQUAL_FREQUENCY_METHODS = ("quantile", "hybrid")
#: ``"none"`` uses the values themselves as categories (no binning).
METHODS = EQUAL_WIDTH_METHODS + EQUAL_FREQUENCY_METHODS + ("uniform", "none")


def _cbrt(n: int) -> int:
    return math.ceil(n ** (1.0 / 3.0))


BIN_COUNT_RULES: dict[str, Callable[[int], int]] = {
    # n^(1/3) and multiples of it: the growth rate of the classical rules.
    "cbrt": _cbrt,
    "2cbrt": lambda n: math.ceil(2.0 * n ** (1.0 / 3.0)),
    "half_cbrt": lambda n: math.ceil(0.5 * n ** (1.0 / 3.0)),
    "sqrt": lambda n: math.ceil(math.sqrt(n)),
    "sturges": lambda n: math.ceil(math.log2(n)) + 1,
    # For absolute MI values rather than rankings: finer bins once there is
    # enough data for the bias correction to stay reliable.
    "accurate": lambda n: math.ceil((1.0 if n < 1000 else 2.0) * n ** (1.0 / 3.0)),
    # At least about 20 rows per bin on average, between 2 and 64 bins.
    "mincount20": lambda n: int(min(64, max(2, n // 20))),
    # sqrt(n / 5) bins: a k x k table then has about 5 rows per cell, the usual
    # chi-square rule of thumb, which keeps the plug-in bias bounded.
    "sqrt_n_over_5": lambda n: max(2, math.floor(math.sqrt(n / 5.0))),
}


def resolve_n_bins(n: int, n_bins: int | str | None, default: str = "cbrt") -> int:
    """Return the bin count for *n* rows from an integer or a rule name."""
    if n_bins is None:
        n_bins = default
    if isinstance(n_bins, str):
        try:
            k = BIN_COUNT_RULES[n_bins](n)
        except KeyError:
            raise ValueError(
                f"unknown n_bins rule {n_bins!r}; use an int or one of "
                f"{sorted(BIN_COUNT_RULES)}"
            ) from None
    elif isinstance(n_bins, (int, np.integer)) and not isinstance(n_bins, bool):
        k = int(n_bins)
    else:
        raise ValueError("n_bins must be a positive int, a rule name or None")
    if k < 1:
        raise ValueError("n_bins must be at least 1")
    return max(1, k)


# ---------------------------------------------------------------------------
# Equal-frequency (rank-based) binning
# ---------------------------------------------------------------------------


def equal_frequency_codes(
    values: np.ndarray, n_bins: int, *, separate_point_masses: bool = False
) -> np.ndarray:
    """Equal-frequency labels; tied values always share a label.

    Each distinct value is assigned the bin that contains the midpoint of its
    run in the sorted data, so a bin holds about ``n / n_bins`` rows and ties
    are never split. With *separate_point_masses*, values that occur at least
    ``n / n_bins`` times get a label of their own and the remaining rows are
    split into equal-frequency bins of the same target size.
    """
    uniq, inv, counts = np.unique(values, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    n = values.size
    if len(uniq) <= n_bins:
        return inv.astype(np.int64)

    labels = np.empty(len(uniq), dtype=np.int64)
    if separate_point_masses:
        heavy = counts >= max(2.0, n / n_bins)
    else:
        heavy = np.zeros(len(uniq), dtype=bool)
    n_heavy = int(heavy.sum())
    labels[heavy] = np.arange(n_heavy)

    light = ~heavy
    light_counts = counts[light]
    n_light = int(light_counts.sum())
    if n_light:
        k_light = max(1, round(n_bins * n_light / n))
        if light.sum() <= k_light:
            light_labels = np.arange(int(light.sum()))
        else:
            mid = np.cumsum(light_counts) - 0.5 * light_counts
            light_labels = np.minimum((mid * k_light / n_light).astype(np.int64), k_light - 1)
        labels[light] = n_heavy + light_labels
    return labels[inv]


# ---------------------------------------------------------------------------
# Equal-width binning
# ---------------------------------------------------------------------------


def _mad_scale(values: np.ndarray) -> float:
    med = np.median(values)
    return 1.4826 * float(np.median(np.abs(values - med)))


def _qn_scale(values: np.ndarray, max_points: int = 2000) -> float:
    """Rousseeuw-Croux Qn scale (Gaussian-consistent), on a fixed subsample.

    Qn is the first quartile of the pairwise distances. The exact algorithm is
    O(n log n) but intricate; a deterministic evenly spaced subsample of the
    sorted data keeps the naive O(m^2) version cheap and close enough for a
    bin width.
    """
    s = np.sort(values)
    if s.size > max_points:
        s = s[np.linspace(0, s.size - 1, max_points).astype(np.int64)]
    m = s.size
    if m < 2:
        return 0.0
    diffs = np.abs(s[:, None] - s[None, :])[np.triu_indices(m, 1)]
    h = m // 2 + 1
    kth = h * (h - 1) // 2
    return 2.2219 * float(np.partition(diffs, kth - 1)[kth - 1])


def _equal_width_count(values: np.ndarray, method: str) -> int:
    """Number of equal-width bins over ``[min, max]`` chosen by *method*."""
    n = values.size
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    if span <= 0:
        return 1
    if method in {"fd", "scott", "sturges", "rice", "doane", "sqrt"}:
        if method == "fd":
            q75, q25 = np.percentile(values, [75, 25])
            width = 2.0 * (q75 - q25) * n ** (-1.0 / 3.0)
        elif method == "scott":
            width = (24.0 * math.sqrt(math.pi) / n) ** (1.0 / 3.0) * float(np.std(values))
        else:
            return len(np.histogram_bin_edges(values, bins=method)) - 1
    elif method == "mad":
        # FD with IQR replaced by its Gaussian-equivalent MAD (IQR = 1.349 sigma).
        width = 2.0 * 1.349 * _mad_scale(values) * n ** (-1.0 / 3.0)
    elif method == "qn":
        width = 2.0 * 1.349 * _qn_scale(values) * n ** (-1.0 / 3.0)
    elif method in {"shimazaki", "knuth"}:
        return _optimised_count(values, method)
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(method)
    if not width > 0:
        return 1
    k = span / width
    return int(min(math.ceil(k), 2**62))


def _candidate_counts(n: int, n_unique: int) -> np.ndarray:
    k_max = max(2, min(n_unique, int(4 * math.sqrt(n)), 1024))
    return np.unique(np.round(np.geomspace(1, k_max, 40)).astype(np.int64))


def _optimised_count(values: np.ndarray, method: str) -> int:
    """Bin count minimising the Shimazaki-Shinomoto cost or maximising Knuth's posterior."""
    from scipy.special import gammaln

    n = values.size
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    scaled = (values - lo) / span
    best_k, best = 1, -np.inf
    for k in _candidate_counts(n, len(np.unique(values))):
        idx = np.minimum((scaled * k).astype(np.int64), k - 1)
        c = np.bincount(idx, minlength=k).astype(np.float64)
        if method == "shimazaki":
            width = span / k
            score = -(2.0 * c.mean() - c.var()) / width**2
        else:
            score = (
                n * math.log(k)
                + gammaln(k / 2.0)
                - k * gammaln(0.5)
                - gammaln(n + k / 2.0)
                + gammaln(c + 0.5).sum()
            )
        if score > best:
            best, best_k = score, int(k)
    return best_k


def equal_width_codes(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Labels of *n_bins* equal-width bins over ``[min, max]`` (np.histogram semantics)."""
    lo, hi = float(values.min()), float(values.max())
    if n_bins <= 1 or hi <= lo:
        return np.zeros(values.size, dtype=np.int64)
    edges = np.linspace(lo, hi, n_bins + 1)
    return np.digitize(values, bins=edges[1:-1]).astype(np.int64)


def bin_codes(
    values: np.ndarray,
    method: str,
    n_bins: int | str | None = None,
    max_bins: int | str | None = None,
) -> np.ndarray:
    """Integer labels for a finite float column (no legacy raw-value fallback).

    For the equal-width methods *max_bins* caps the bin count (an int or a
    :data:`BIN_COUNT_RULES` name); without a cap the count is still limited to
    the number of distinct values so the rule cannot exhaust memory.
    """
    n = values.size
    n_unique = len(np.unique(values))
    if method in EQUAL_FREQUENCY_METHODS:
        k = resolve_n_bins(n, n_bins)
        return equal_frequency_codes(
            values, k, separate_point_masses=(method == "hybrid")
        )
    if method == "uniform":
        k = resolve_n_bins(n, n_bins)
    elif method in EQUAL_WIDTH_METHODS:
        k = _equal_width_count(values, method)
    else:
        raise ValueError(f"unknown binning method {method!r}; use one of {METHODS}")
    if max_bins is not None:
        k = min(k, resolve_n_bins(n, max_bins))
    k = max(1, min(k, n_unique))
    return equal_width_codes(values, k)
