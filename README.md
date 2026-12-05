# pymutualinfo

[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://github.com/calebdame/pymutualinfo/blob/main/LICENSE)

Fast, accurate mutual information for ranking and selecting features in tabular data,
with redundancy-aware selectors (mRMR, CMIM, JMI) and native support for NaN and
string columns.

## Install

```bash
pip install pymutualinfo
```

The package imports as `fastmi`:

```python
import fastmi
```

Requires Python 3.10 or newer. Dependencies: NumPy, pandas, scikit-learn, joblib and
tqdm.

## Quick start

```python
from fastmi import select_features_by_mutual_information, select_features_by_mrmr

scores = select_features_by_mutual_information(X, y, target_type="binary")  # MI per column, in nats
order = select_features_by_mrmr(X, y, target_type="binary")                  # column indices, best first
```

`X` is a pandas DataFrame or a 2-D NumPy array and `y` the target. Use
`target_type="classification"` for multiclass labels and `"continuous"` for regression
targets.

## Why pymutualinfo

**Better rankings than scikit-learn's KSG estimator.** On 800 synthetic datasets with
exact ground-truth MI (heavy tails, skew, point masses, integer columns, weak and strong
signals), the default estimator orders features much closer to the true order:

| Estimator | Spearman with true MI order | Precision@k |
|---|---|---|
| **fastmi (default)** | **0.85** | **0.90** |
| scikit-learn KSG (`mutual_info_classif` / `mutual_info_regression`) | 0.67 | 0.74 |
| scikit-learn KSG on rank-transformed columns | 0.68 | 0.75 |
| fastmi 0.1 (Freedman-Diaconis bins) | 0.58 | 0.69 |

**Much faster.** Single process unless noted:

| Case | Speed-up over scikit-learn |
|---|---|
| Continuous features, n = 1e3 to 1e6 | 9-31x |
| Default scoring, p = 50, n = 2e4 | about 50x (0.04 s vs 2.15 s) |
| n = 1e6, p = 100, 8 processes on both sides | 18x (1.9 s vs 35 s) |
| Continuous target, low-cardinality integer features | 45-55x |
| Continuous target, high-cardinality (ID-like) integer features, n = 1e4 | about 900x (0.006 s vs 5.5 s) |

**Takes real-world data as is.** NaN forms its own category, string and categorical
columns are encoded for you (`encoding="label"` or `"frequency"`), and integer columns
are treated as categories or as ordinal values, whichever carries more information.
scikit-learn's estimators accept neither NaN nor strings.

**Selects features, not just scores them.** mRMR, CMIM and JMI penalise redundancy, so
near-duplicate columns do not crowd out independent signals.
`pairwise_interaction_information` screens for pairs, such as XOR, that are informative
only together.

The full results and the commands that reproduce them are in
[benchmarks/RESULTS.md](https://github.com/calebdame/pymutualinfo/blob/main/benchmarks/RESULTS.md)
(speed and selection against scikit-learn) and
[research/BINNING.md](https://github.com/calebdame/pymutualinfo/blob/main/research/BINNING.md)
(estimator study: ranking quality, absolute error, speed).

## scikit-learn pipelines

`FastMISelector`, `MRMRSelector`, `CMIMSelector` and `JMISelector` are scikit-learn
transformers:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from fastmi import CMIMSelector

pipe = Pipeline([
    ("select", CMIMSelector(k_features=20, target_type="binary")),
    ("model", LogisticRegression()),
])
pipe.fit(X, y)
```

They support `get_feature_names_out` and `set_output(transform="pandas")`.

## Choosing settings

The defaults are tuned for ranking and selecting features. For accurate absolute MI
values at n >= 5000, use `n_bins="accurate"`. For small samples with very strong
dependence, a kNN estimator on ranks is more accurate. The
[settings-by-goal table](https://github.com/calebdame/pymutualinfo/blob/main/docs/mutual_information.md#which-settings-for-which-goal)
covers these cases and the binning, bias-correction and integer-column options.

## Documentation

- [Mutual information](https://github.com/calebdame/pymutualinfo/blob/main/docs/mutual_information.md):
  `select_features_by_mutual_information`, `pairwise_mutual_information`,
  `select_features_by_mrmr` and the estimator options.
- [Feature selection](https://github.com/calebdame/pymutualinfo/blob/main/docs/feature_selection.md):
  CMIM, JMI, interaction information and the scikit-learn selectors.
- [Encoding](https://github.com/calebdame/pymutualinfo/blob/main/docs/encoding.md) and
  [utilities](https://github.com/calebdame/pymutualinfo/blob/main/docs/utils.md).
- [Changelog](https://github.com/calebdame/pymutualinfo/blob/main/CHANGELOG.md).

## Leak-free modeling

Selecting features on the full dataset and then evaluating on the same rows overstates
performance. The companion package
[outofsample](https://github.com/calebdame/outofsample) (`pip install outofsample`)
wraps scikit-learn estimators and pipelines, including a fastmi selector step, so that
every row is predicted by a model that never saw it.

## Migrating from `fast_mi`

The package was called `fast_mi` before 0.2.0. `import fast_mi` still works but emits a
`DeprecationWarning`; replace it with `import fastmi`. Version 0.2.0 also changes the
default estimator, so scores differ from 0.1.0; `binning="fd", bias_correction="shuffle"`
reproduces the old scores. See the
[changelog](https://github.com/calebdame/pymutualinfo/blob/main/CHANGELOG.md).

## License

BSD 3-Clause. See [LICENSE](https://github.com/calebdame/pymutualinfo/blob/main/LICENSE).
