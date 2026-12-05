"""Estimator variants evaluated by the binning study.

Each estimator maps ``(X, y, target_type)`` to one score per column. Histogram
estimators reuse the package internals (``discretize``, ``_mi_discrete``) so they
measure exactly what the library computes; ``fd/shuffle`` reproduces the public
``select_features_by_mutual_information`` scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.stats import rankdata

from pymutualinfo.binning import BIN_COUNT_RULES
from pymutualinfo.mutual_information import _mi_discrete
from pymutualinfo.utils import discretize, discretize_with_missing


# Extra bin-count rules for the k sweep: ceil(c * n^(1/3)) with at least 2 bins.
for _c in (0.35, 0.5, 0.7, 1.0, 1.4):
    BIN_COUNT_RULES.setdefault(f"{_c}cbrt", lambda n, c=_c: max(2, int(np.ceil(c * n ** (1 / 3)))))


@dataclass(frozen=True)
class HistogramEstimator:
    method: str = "fd"
    n_bins: int | str | None = None
    correction: str = "shuffle"
    max_bins: int | str | None = None
    max_categories: int | None = None
    n_shuffles: int = 10
    score: str = "mi"  # "mi", "chi2_z" or "shuffle_z"
    label: str = ""

    @property
    def name(self) -> str:
        if self.label:
            return self.label
        k = f"[{self.n_bins}]" if self.n_bins is not None else ""
        cap = f"<={self.max_bins}" if self.max_bins is not None else ""
        ints = "+ints" if self.max_categories is not None else ""
        score = "" if self.score == "mi" else f"/{self.score}"
        return f"{self.method}{k}{cap}{ints}/{self.correction}{score}"

    def binning_kwargs(self) -> dict:
        kw = dict(method=self.method)
        if self.n_bins is not None:
            kw["n_bins"] = self.n_bins
        if self.max_bins is not None:
            kw["max_bins"] = self.max_bins
        if self.max_categories is not None:
            kw["max_categories"] = self.max_categories
        return kw

    def discretize_target(self, y: np.ndarray, target_type: str) -> np.ndarray:
        if target_type in {"continuous", "regression"}:
            return discretize(np.asarray(y, dtype=np.float64), **self.binning_kwargs())
        return np.unique(y, return_inverse=True)[1].reshape(-1)

    def pair_score(self, dx: np.ndarray, dy: np.ndarray) -> float:
        n = dx.size
        if self.score == "mi":
            return _mi_discrete(dx, dy, correction=self.correction, n_shuffles=self.n_shuffles) / n
        plugin = _mi_discrete(dx, dy, correction="none") / n
        if self.score == "chi2_z":
            df = max(1, (len(np.unique(dx)) - 1) * (len(np.unique(dy)) - 1))
            return (2.0 * n * plugin - df) / np.sqrt(2.0 * df)
        if self.score == "shuffle_z":
            _, fx = np.unique(dx, return_inverse=True)
            _, fy = np.unique(dy, return_inverse=True)
            rng = np.random.default_rng(0)
            null = np.array(
                [_mi_discrete(fx, rng.permutation(fy), correction="none") / n for _ in range(self.n_shuffles)]
            )
            return (plugin - null.mean()) / max(null.std(ddof=1), 1e-12)
        raise ValueError(self.score)

    def __call__(self, X: np.ndarray, y: np.ndarray, target_type: str) -> np.ndarray:
        dy = self.discretize_target(y, target_type)
        kw = self.binning_kwargs()
        out = np.empty(X.shape[1])
        for j in range(X.shape[1]):
            x = X[:, j]
            if np.nanstd(x) == 0:
                out[j] = 0.0
                continue
            out[j] = self.pair_score(discretize_with_missing(x, **kw), dy)
        return out


@dataclass(frozen=True)
class KSGEstimator:
    """scikit-learn's kNN (Kraskov) estimator, optionally on ranks."""

    n_neighbors: int = 3
    on_ranks: bool = False

    @property
    def name(self) -> str:
        return "sklearn_ksg" + ("_ranks" if self.on_ranks else "")

    def __call__(self, X, y, target_type):
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

        if self.on_ranks:
            X = np.apply_along_axis(rankdata, 0, X)
        if target_type in {"continuous", "regression"}:
            yy = rankdata(y) if self.on_ranks else np.asarray(y, dtype=float)
            return mutual_info_regression(X, yy, n_neighbors=self.n_neighbors, random_state=0)
        return mutual_info_classif(X, y, n_neighbors=self.n_neighbors, random_state=0)


def darbellay_vajda_mi(x: np.ndarray, y: np.ndarray, threshold: float = 7.815) -> float:
    """Adaptive-partition MI (Darbellay & Vajda 1999) on ranks; continuous pairs only."""
    n = x.size
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    ry = np.argsort(np.argsort(y, kind="stable"), kind="stable")
    total = 0.0
    stack = [(np.arange(n), 0, n, 0, n, True)]
    while stack:
        idx, x0, x1, y0, y1, force = stack.pop()
        m = idx.size
        wx, wy = x1 - x0, y1 - y0
        split = False
        if m >= 4 and wx >= 2 and wy >= 2:
            xm, ym = (x0 + x1) // 2, (y0 + y1) // 2
            a = rx[idx] < xm
            b = ry[idx] < ym
            parts = [idx[a & b], idx[a & ~b], idx[~a & b], idx[~a & ~b]]
            fx = (xm - x0) / wx
            fy = (ym - y0) / wy
            expected = m * np.array([fx * fy, fx * (1 - fy), (1 - fx) * fy, (1 - fx) * (1 - fy)])
            counts = np.array([p.size for p in parts])
            chi2 = float(np.sum((counts - expected) ** 2 / expected))
            split = force or chi2 > threshold
        if split:
            stack.extend(
                [
                    (parts[0], x0, xm, y0, ym, False),
                    (parts[1], x0, xm, ym, y1, False),
                    (parts[2], xm, x1, y0, ym, False),
                    (parts[3], xm, x1, ym, y1, False),
                ]
            )
        elif m:
            total += m * np.log(m * n / (wx * wy))
    return total / n


@dataclass(frozen=True)
class DVEstimator:
    @property
    def name(self) -> str:
        return "darbellay_vajda"

    def __call__(self, X, y, target_type):
        if target_type not in {"continuous", "regression"}:
            raise ValueError("Darbellay-Vajda needs a continuous target")
        return np.array([darbellay_vajda_mi(X[:, j], y) for j in range(X.shape[1])])


H = HistogramEstimator

LEGACY = H(label="fd/shuffle (current)")

BINNING_VARIANTS: list[Callable] = [
    LEGACY,
    H("fd", max_categories=64, label="fd+ints/shuffle"),
    H("fd", max_bins="2cbrt", max_categories=64),
    H("scott", max_categories=64),
    H("sturges", max_categories=64),
    H("rice", max_categories=64),
    H("doane", max_categories=64),
    H("mad", max_categories=64),
    H("qn", max_categories=64),
    H("shimazaki", max_categories=64),
    H("knuth", max_categories=64),
    H("uniform", "cbrt", max_categories=64),
    H("quantile", "cbrt", max_categories=64),
    H("hybrid", "cbrt", max_categories=64),
    H("hybrid", "half_cbrt", max_categories=64),
    H("hybrid", "2cbrt", max_categories=64),
    H("hybrid", "sqrt_n_over_5", max_categories=64),
    H("hybrid", 8, max_categories=64),
    H("hybrid", 16, max_categories=64),
    H("hybrid", 32, max_categories=64),
]

CORRECTION_VARIANTS: list[Callable] = [
    H("hybrid", "cbrt", correction=c, max_categories=64)
    for c in ["none", "shuffle", "shuffle_mean", "miller_madow", "grassberger", "chao_shen"]
] + [
    H("hybrid", "cbrt", correction="none", max_categories=64, score="chi2_z"),
    H("hybrid", "cbrt", correction="none", max_categories=64, score="shuffle_z"),
    H("fd", correction="miller_madow", label="fd/miller_madow"),
    H("fd", correction="shuffle_mean", label="fd/shuffle_mean"),
    H("fd", correction="none", label="fd/none"),
] + [
    H("hybrid", k, correction="miller_madow", max_categories=64)
    for k in ["half_cbrt", "2cbrt", "sqrt_n_over_5", 8, 16]
] + [
    H("quantile", "cbrt", correction="miller_madow", max_categories=64),
    H("hybrid", "cbrt", correction="miller_madow"),
    H("hybrid", "cbrt", correction="shuffle"),
    H("hybrid", "half_cbrt", correction="miller_madow", label="hybrid[half_cbrt]/miller_madow"),
    H("hybrid", "half_cbrt", correction="auto", max_categories=32, label="hybrid[half_cbrt]/auto (proposed)"),
    H("hybrid", "half_cbrt", correction="shuffle_mean", max_categories=64),
]

REFERENCE = [KSGEstimator(), KSGEstimator(on_ranks=True)]
