"""Scikit-learn compatible feature selectors using fast mutual information routines."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .mutual_information import (
    select_features_by_mutual_information,
    select_features_by_mrmr,
)
from .feature_selection import select_features_by_cmim, select_features_by_jmi


class _BaseSelector(BaseEstimator, TransformerMixin):
    """Base class for MI-based feature selectors."""

    def __init__(
        self,
        *,
        k_features: Optional[int] = None,
        target_type: str | None = None,
        sample: float = 1.0,
        random_state: int | np.random.Generator | np.random.RandomState | None = None,
        encoding: str | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        backend: str = "multiprocessing",
        binning: str | None = None,
        n_bins: int | str | None = None,
        bias_correction: str | None = None,
        discrete_features=None,
    ) -> None:
        self.k_features = k_features
        self.target_type = target_type
        self.sample = sample
        self.random_state = random_state
        self.encoding = encoding
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.backend = backend
        self.binning = binning
        self.n_bins = n_bins
        self.bias_correction = bias_correction
        self.discrete_features = discrete_features

    def _select(self, X, y):
        raise NotImplementedError

    def fit(self, X, y):  # type: ignore[override]
        self.n_features_in_ = int(np.shape(X)[1]) if np.ndim(X) == 2 else 0
        if isinstance(X, pd.DataFrame) and all(isinstance(c, str) for c in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        ranking = self._select(X, y)
        self.ranking_ = np.asarray(ranking)
        n_ranked = int(self.ranking_.shape[0])
        if self.k_features is None:
            self.k_features_ = n_ranked
        else:
            self.k_features_ = min(int(self.k_features), n_ranked)
            if self.k_features_ < int(self.k_features):
                warnings.warn(
                    f"k_features={self.k_features} but only {n_ranked} features "
                    "were ranked (e.g. removed by min_relevance/min_redundancy); "
                    f"transform will return {n_ranked} columns.",
                    UserWarning,
                    stacklevel=2,
                )
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "ranking_"):
            raise RuntimeError("The selector has not been fitted yet.")

    def transform(self, X):  # type: ignore[override]
        self._check_fitted()
        if np.ndim(X) != 2 or np.shape(X)[1] != self.n_features_in_:
            raise ValueError(
                f"X has {np.shape(X)[-1] if np.ndim(X) else 0} features, but "
                f"{type(self).__name__} was fitted with {self.n_features_in_}."
            )
        cols = self.ranking_[: self.k_features_]
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, cols]
        return np.asarray(X)[:, cols]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return the names of the selected features, in ranking order."""
        self._check_fitted()
        if input_features is None:
            if hasattr(self, "feature_names_in_"):
                names = self.feature_names_in_
            else:
                names = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        else:
            names = np.asarray(input_features, dtype=object)
            if len(names) != self.n_features_in_:
                raise ValueError(
                    f"input_features has {len(names)} names, expected {self.n_features_in_}."
                )
            if hasattr(self, "feature_names_in_") and not np.array_equal(
                names, self.feature_names_in_
            ):
                raise ValueError("input_features does not match feature_names_in_.")
        return np.asarray(names[self.ranking_[: self.k_features_]], dtype=object)


class FastMISelector(_BaseSelector):
    """Select features by ranking mutual information with the target."""

    def _select(self, X, y):
        scores = select_features_by_mutual_information(
            X,
            y,
            target_type=self.target_type,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            sample=self.sample,
            random_state=self.random_state,
            encoding=self.encoding,
            backend=self.backend,
            binning=self.binning,
            n_bins=self.n_bins,
            bias_correction=self.bias_correction,
            discrete_features=self.discrete_features,
        )
        return np.argsort(scores)[::-1]


class MRMRSelector(_BaseSelector):
    """Select features using the mRMR criterion."""

    def _select(self, X, y):
        return select_features_by_mrmr(
            X,
            y,
            target_type=self.target_type,
            sample=self.sample,
            random_state=self.random_state,
            encoding=self.encoding,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            backend=self.backend,
            binning=self.binning,
            n_bins=self.n_bins,
            bias_correction=self.bias_correction,
            discrete_features=self.discrete_features,
        )


class CMIMSelector(_BaseSelector):
    """Select features using the CMIM criterion."""

    def __init__(
        self,
        *,
        k_features: Optional[int] = None,
        target_type: str | None = None,
        sample: float = 1.0,
        random_state: int | np.random.Generator | np.random.RandomState | None = None,
        encoding: str | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        backend: str = "multiprocessing",
        binning: str | None = None,
        n_bins: int | str | None = None,
        bias_correction: str | None = None,
        discrete_features=None,
        min_relevance: float | None = None,
        min_redundancy: float | None = None,
    ) -> None:
        super().__init__(
            k_features=k_features,
            target_type=target_type,
            sample=sample,
            random_state=random_state,
            encoding=encoding,
            n_jobs=n_jobs,
            verbose=verbose,
            backend=backend,
            binning=binning,
            n_bins=n_bins,
            bias_correction=bias_correction,
            discrete_features=discrete_features,
        )
        self.min_relevance = min_relevance
        self.min_redundancy = min_redundancy

    def _select(self, X, y):
        return select_features_by_cmim(
            X,
            y,
            target_type=self.target_type,
            sample=self.sample,
            random_state=self.random_state,
            encoding=self.encoding,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            backend=self.backend,
            binning=self.binning,
            n_bins=self.n_bins,
            bias_correction=self.bias_correction,
            discrete_features=self.discrete_features,
            min_relevance=self.min_relevance,
            min_redundancy=self.min_redundancy,
        )


class JMISelector(_BaseSelector):
    """Select features using the JMI criterion."""

    def _select(self, X, y):
        return select_features_by_jmi(
            X,
            y,
            target_type=self.target_type,
            sample=self.sample,
            random_state=self.random_state,
            encoding=self.encoding,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            backend=self.backend,
            binning=self.binning,
            n_bins=self.n_bins,
            bias_correction=self.bias_correction,
            discrete_features=self.discrete_features,
        )
