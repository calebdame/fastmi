# Mutual Information Functions

The `pymutualinfo.mutual_information` module implements fast helpers for computing mutual information (MI) between features. The implementation is designed to work efficiently on large data sets by using a bias‑corrected discrete estimator and optionally running computations in parallel.

## `select_features_by_mutual_information`

```python
select_features_by_mutual_information(
    features: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray,
    *,
    target_type: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    sample: float = 1.0,
    encoding: str | None = None,
    backend: str = "multiprocessing",
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
) -> np.ndarray
```

Scores each feature column against a target vector and returns the MI values. Non‑numeric columns may be automatically encoded. The result is normalized by the number of samples.

### Parameters

| Name | Type | Description |
|------|------|-------------|
| `features` | `pandas.DataFrame` or `numpy.ndarray` | Input feature matrix. |
| `target` | `pandas.Series` or `numpy.ndarray` | Target values corresponding to each row of `features`. |
| `target_type` | `"binary"`, `"classification"`, `"continuous"` or `"regression"` | Indicates the type of `target`. Defaults to `"binary"`. |
| `n_jobs` | `int` | Number of worker processes. Use `-1` for half of available CPUs. Worth it once a serial run takes more than about a second; at n=1e6, p=40, 4 processes are 2.6x faster. |
| `verbose` | `bool` | Display a progress bar when `True`. |
| `sample` | `float` | Randomly sample this fraction of rows before computing MI. Must lie in `(0, 1]`. |
| `random_state` | `int`, `Generator`, `RandomState` or `None` | Seed for the row sampling used when `sample < 1`. `None` uses the global NumPy random state. All functions and selectors accept it. |
| `encoding` | `str` | Optional encoding strategy for non‑numeric columns (`"label"` or `"frequency"`). |
| `backend` | `"multiprocessing"` or `"joblib"` | Backend used when computing in parallel. |
| `binning` | `str` | Binning rule for numeric columns; see [Estimator options](#estimator-options). |
| `n_bins` | `int` or `str` | Bin count for the equal-frequency and uniform rules. |
| `bias_correction` | `str` | Bias correction of the plug-in estimate; see [Estimator options](#estimator-options). |

### Returns

A NumPy array of MI scores (in nats), one for each feature column.

Scores are bias-corrected plug-in estimates (see [Estimator options](#estimator-options)).
For independent variables the corrected estimate can dip slightly below zero, so
reported scores are clipped at 0. The same applies to `pairwise_mutual_information` and to the
`relevance`/`redundancy` values returned by the rankers. Rankings are computed from the
unclipped estimates.

Missing values (`NaN`) in a feature form their own category. `+inf` and `-inf` are
treated as missing, grouped with `NaN`, and a `UserWarning` names the affected columns.

### Example

```python
import pandas as pd
from pymutualinfo.mutual_information import select_features_by_mutual_information

X = pd.DataFrame({
    "a": [0, 1, 1, 0],
    "b": [1, 2, 1, 0],
})
y = pd.Series([0, 1, 1, 0])

scores = select_features_by_mutual_information(X, y, target_type="binary")
```

## `pairwise_mutual_information`

```python
pairwise_mutual_information(
    features: pd.DataFrame | np.ndarray,
    *,
    sample: float = 1.0,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    backend: str = "multiprocessing",
) -> np.ndarray
```

Computes a symmetric matrix of MI scores between all pairs of feature columns.

### Returns

A square matrix where `matrix[i, j]` is the MI between column `i` and column `j`.

## `select_features_by_mrmr`

```python
select_features_by_mrmr(
    features: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray,
    *,
    target_type: str | None = None,
    sample: float = 1.0,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    backend: str = "multiprocessing",
    return_scores: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray
```

Ranks features using the minimal‑Redundancy‑Maximal‑Relevance (mRMR) criterion. When `return_scores` is `True`, the function also returns the relevance scores and redundancy matrix used in the ranking.

### Example

```python
from pymutualinfo.mutual_information import select_features_by_mrmr

ranking = select_features_by_mrmr(X, y, target_type="binary")
```

This returns an array of feature indices in the order they should be selected.

## Estimator options

Every function and selector accepts `binning`, `n_bins`, `bias_correction` and
`discrete_features`. `None` uses the module defaults: `binning="hybrid"`,
`n_bins="half_cbrt"` and `bias_correction="auto"`. They were chosen for ranking
quality; see `research/BINNING.md`. `binning="fd", bias_correction="shuffle"`
reproduces the scores of earlier versions. For more accurate absolute MI values
(at the cost of slightly noisier rankings), use `n_bins="accurate"`.

### Which settings for which goal

| Goal | Settings |
|------|----------|
| Rank or select features | defaults (`binning="hybrid"`, `n_bins="half_cbrt"`, `bias_correction="auto"`) |
| Absolute MI values, n >= 5000 | `n_bins="accurate"`: same speed as the default, RMSE about 5x lower |
| Absolute MI values, small n or very strong dependence | scikit-learn's KSG estimator on rank-transformed columns (recipe below), 10-50x slower |
| Scores of earlier versions (FD rule) | `binning="fd", bias_correction="shuffle"` |

The default's coarse bins (`ceil(n^(1/3) / 2)`) rank features best, but they
underestimate strong smooth dependence: at a Gaussian correlation of 0.9 the bias is
about -0.13 nats. All continuous features lose the same fraction for a given
dependence strength, so the order is preserved. `n_bins="accurate"` uses
`ceil(n^(1/3))` bins below 1000 rows and `ceil(2 n^(1/3))` from there on; its bias at
a correlation of 0.9 is about -0.04.

KSG on ranks, for absolute values at small n:

```python
import numpy as np
from scipy.stats import rankdata
from sklearn.feature_selection import mutual_info_regression

mi = mutual_info_regression(np.apply_along_axis(rankdata, 0, X), rankdata(y))
```

`discrete_features` lists columns whose values are categories, never binned:
`"auto"` (default; the non-numeric columns encoded by `encoding`, plus the
integer-view choice described under [Integer columns](#integer-columns)),
`True`/`False`, column indices or a boolean mask. With an explicit value, integer
columns that are not listed are binned.

`binning` (see `pymutualinfo.binning.METHODS`):

| Value | Rule |
|-------|------|
| `"fd"` | Freedman-Diaconis equal-width bins. Integer-valued columns, and columns for which the rule asks for at least as many bins as distinct values, are used unbinned (legacy behaviour). |
| `"scott"`, `"sturges"`, `"rice"`, `"doane"`, `"sqrt"` | NumPy's equal-width rules. |
| `"mad"`, `"qn"` | FD with the IQR replaced by a MAD- or Qn-based scale. |
| `"shimazaki"`, `"knuth"` | Equal-width bin count chosen by the Shimazaki-Shinomoto cost or Knuth's posterior. |
| `"uniform"` | `n_bins` equal-width bins. |
| `"quantile"` | `n_bins` equal-frequency bins (rank-based, so invariant to monotone transforms). Ties are never split. |
| `"hybrid"` | Like `"quantile"`, but every value repeated at least `n / n_bins` times (the zero of zero-inflated data, a censoring cap) gets a bin of its own. |

`n_bins` is an integer or a rule from `pymutualinfo.binning.BIN_COUNT_RULES`, such as
`"cbrt"` (`ceil(n ** (1/3))`) or `"half_cbrt"` (`ceil(n ** (1/3) / 2)`). Columns with
no more distinct values than `n_bins` are never merged. Class labels of a discrete
target are never binned.

### Integer columns

Except for `"fd"`, integer-valued columns with at most 32 distinct values
(`DEFAULT_MAX_CATEGORIES`) are used as categories. A column with more may be ordinal
(counts, amounts: rank bins keep the signal) or nominal (codes, IDs: rank bins mix
unrelated codes). With `discrete_features="auto"`, the view with the larger
bias-corrected MI with the target is used. Both views underestimate the true MI, so the
larger one is the better estimate. `pairwise_mutual_information` has no target, so it
chooses per pair. The choice needs a correction that stays unbiased on very sparse
tables (`"auto"`, `"shuffle"`, `"shuffle_mean"` or `"expected"`); with the others,
such columns are binned.

`bias_correction` (see `pymutualinfo.mutual_information.BIAS_CORRECTIONS`):

| Value | Correction |
|-------|------------|
| `"shuffle"` | Subtract the plug-in MI of one fixed-seed permutation of the target. |
| `"shuffle_mean"` | Subtract the mean over 10 fixed-seed permutations. |
| `"auto"` | `"miller_madow"` when the joint table has at least 8 rows per occupied cell, `"shuffle_mean"` at 3 or fewer, and a linear blend in between (`AUTO_RULE`). |
| `"miller_madow"` | Subtract `(m_xy - m_x - m_y + 1) / (2n)` (occupied cells); deterministic and free. |
| `"expected"` | Subtract the exact expectation under permutation (slow for large tables). |
| `"grassberger"`, `"chao_shen"` | Entropy-estimator based MI. |
| `"jackknife"` | Delete-one jackknife of the plug-in entropies (closed form, no resampling). |
| `"none"` | Plug-in estimate. |

`research/BINNING.md` compares these options.

