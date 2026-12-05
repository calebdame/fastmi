"""Utility functions for discretization and other helpers."""

from __future__ import annotations

import numpy as np

from .binning import bin_codes


def discretize(
    values: np.ndarray,
    method: str = "fd",
    n_bins: int | str | None = None,
    *,
    max_bins: int | str | None = None,
    max_categories: int | None = None,
) -> np.ndarray:
    """Discretize a numeric array.

    Parameters
    ----------
    values : numpy.ndarray
        Values to discretize (no NaNs; see :func:`discretize_with_missing`).
    method : str, default "fd"
        Binning rule, one of :data:`pymutualinfo.binning.METHODS`. ``"fd"`` is the
        Freedman-Diaconis rule with its legacy behaviour (see below).
        ``"quantile"`` and ``"hybrid"`` are equal-frequency (rank-based) rules;
        ``"hybrid"`` also gives each heavy point mass its own bin. ``"none"``
        returns *values* unchanged (each distinct value is a category).
    n_bins : int or str, optional
        Bin count for ``"quantile"``, ``"hybrid"`` and ``"uniform"``: an integer
        or a rule name from :data:`pymutualinfo.binning.BIN_COUNT_RULES` (default
        ``"cbrt"``, i.e. ``ceil(n ** (1/3))``).
    max_bins : int or str, optional
        Upper bound on the bin count of the equal-width rules.
    max_categories : int, optional
        Integer-valued input with at most this many distinct values is returned
        unchanged (one category per value); with more it is binned like
        continuous input. ``None`` keeps integer-valued input unchanged for the
        legacy ``"fd"`` rule and bins it for every other rule (the
        equal-frequency rules still keep columns with at most ``n_bins``
        distinct values unchanged).

    Returns
    -------
    numpy.ndarray
        Discrete representation of *values*. With the default ``"fd"`` rule,
        integer-valued input is returned unchanged, as is input for which the
        rule yields at least as many bins as unique values; otherwise integer bin
        labels in ``[0, n_bins)`` are returned. The other rules always return
        integer labels for float input that needs binning and never more labels
        than distinct values.
    """
    values = np.asarray(values)
    if method == "none" or values.size == 0 or not np.issubdtype(values.dtype, np.number):
        return values
    is_float = np.issubdtype(values.dtype, np.floating)
    # Exact check: ``np.allclose`` would treat large-magnitude (> ~1e5) or
    # tiny-scale continuous values as integers and skip binning entirely.
    integer_valued = not is_float or np.array_equal(values, np.round(values))
    if integer_valued:
        legacy = method == "fd" and max_bins is None
        if (max_categories is None and legacy) or (
            max_categories is not None and len(np.unique(values)) <= max_categories
        ):
            return values
        values = values.astype(np.float64)

    if method != "fd" or max_bins is not None:
        return bin_codes(values, method, n_bins=n_bins, max_bins=max_bins)

    n_unique = len(np.unique(values))
    # Decide on the Freedman-Diaconis bin count before materialising edges: a
    # tiny IQR relative to the range (zero-inflated or heavy-tailed data) can
    # otherwise request billions of bins and exhaust memory.
    q75, q25 = np.percentile(values, [75, 25])
    width = 2.0 * (q75 - q25) * values.size ** (-1.0 / 3.0)
    if width > 0 and (values.max() - values.min()) / width >= n_unique:
        return values

    edges = np.histogram_bin_edges(values, bins="fd")
    if len(edges) - 1 >= n_unique:
        return values

    # Interior edges give labels 0..n_bins-1 with np.histogram semantics (the
    # maximum falls in the last bin), deterministically and without jitter.
    return np.digitize(values, bins=edges[1:-1])


def discretize_with_missing(values: np.ndarray, **kwargs) -> np.ndarray:
    """Discretize *values*, mapping NaN entries to their own category.

    Arrays without NaNs are passed to :func:`discretize` unchanged. Otherwise the
    non-missing entries are discretized and factorised to ``0..k-1`` and NaNs
    are assigned the label ``k``. Keyword arguments are passed to
    :func:`discretize`.
    """
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.floating):
        return discretize(values, **kwargs)
    mask = np.isnan(values)
    if not mask.any():
        return discretize(values, **kwargs)
    out = np.empty(values.shape, dtype=np.float64)
    _, codes = np.unique(discretize(values[~mask], **kwargs), return_inverse=True)
    out[~mask] = codes.reshape(-1)
    out[mask] = codes.max() + 1 if codes.size else 0
    return out
