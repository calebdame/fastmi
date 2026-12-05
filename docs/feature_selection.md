# Feature Selection Algorithms

The `pymutualinfo.feature_selection` module implements wrappers around the
mutual‑information routines to perform greedy feature ranking.  The following
methods are provided:

* `select_features_by_mrmr`
* `select_features_by_cmim`
* `select_features_by_jmi`

In addition to the function APIs, scikit‑learn compatible transformers are
available in `pymutualinfo.sklearn`:

* `FastMISelector`
* `MRMRSelector`
* `CMIMSelector`
* `JMISelector`

Each function or class returns a ranking of feature indices from most to least
important, and the classes follow the `BaseEstimator`/`TransformerMixin` API so
they can be dropped into an `sklearn.pipeline.Pipeline`.

## Examples

```python
import pandas as pd
from pymutualinfo.feature_selection import (
    select_features_by_cmim,
    select_features_by_jmi,
)
from pymutualinfo.mutual_information import select_features_by_mrmr

X = pd.DataFrame({
    "x1": [0, 1, 1, 0],
    "x2": [1, 2, 1, 0],
    "x3": [0, 0, 1, 1],
})
y = pd.Series([0, 1, 1, 0])

print(select_features_by_mrmr(X, y, target_type="binary"))
print(select_features_by_cmim(X, y, target_type="binary"))
print(select_features_by_jmi(X, y, target_type="binary"))
```

All three functions return a ranking of columns from the most to the least
useful feature.  While the chosen order may differ slightly depending on the
criterion, relevant features tend to appear before redundant ones.

## Pipeline Example

The selectors can also be used as transformers inside a scikit‑learn pipeline:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import pandas as pd
from pymutualinfo.sklearn import CMIMSelector

X = pd.DataFrame({
    "x1": [0, 1, 1, 0],
    "x2": [1, 2, 1, 0],
    "x3": [0, 0, 1, 1],
})
y = pd.Series([0, 1, 1, 0])

pipe = Pipeline([
    ("select", CMIMSelector(k_features=2, target_type="binary")),
    ("model", LogisticRegression()),
])
pipe.fit(X, y)
```

Here `CMIMSelector` performs feature ranking before passing the selected
columns to the classifier.

## Relevance and Redundancy Thresholds

`select_features_by_cmim` can prune the search space by specifying
`min_relevance` and `min_redundancy`. Features whose mutual information with
the target falls below `min_relevance`, or whose maximum pairwise mutual
information with any other feature is below `min_redundancy`, are removed before
the greedy ranking begins. Tightening these thresholds reduces the number of
features that need to be scored and can accelerate execution. However, overly
aggressive filtering may discard weak yet useful predictors and lead to lower
model accuracy, so the values should be chosen with care.

## Target handling

All rankers honour `target_type`. Targets with `"binary"` or `"classification"`
(the default is `"binary"`) are used as class labels as-is: string, categorical
and non-integer labels are supported and classes are never binned. Targets with
`"continuous"` or `"regression"` are discretised with the same binning rule as the
features (by default equal-frequency bins on ranks).
A `UserWarning` is raised when a discrete `target_type` receives non-integer
float values, which usually means `target_type="continuous"` was intended.

## How the criteria compare with the reference definitions

All three rankers are greedy. They pick the feature with the highest score, add it to
the selected set `S`, and repeat. Every MI term uses the bias-corrected discrete
estimator, in nats.

| Method | Reference score for candidate `X` | `pymutualinfo` score |
|---|---|---|
| mRMR (Peng et al., 2005, MID form) | `I(X;Y) - mean_{s in S} I(X;s)` | Same. |
| CMIM (Fleuret, 2004) | `min( I(X;Y), min_{s in S} I(X;Y given s) )` | `I(X;Y)` while `S` is empty, then `min_{s in S} I(X;Y given s)`. The `I(X;Y)` term is not part of the minimum after the first pick. |
| JMI (Yang & Moody, 1999; Brown et al., 2012) | `sum_{s in S} I(X,s;Y)` | `I(X;Y) + sum_{s in S} I(X,s;Y)`. The relevance term stays in the sum. |

Further details:

- **CMIM:** the conditional MI is computed with the chain rule, as
  `I(X;Y given s) = I(X;(Y,s)) - I(X;s)`. Each term is bias-corrected on its own, so
  the difference can be slightly negative.
- **CMIM speed:** scores are updated incrementally against the most recently selected
  feature only. This gives the same result as recomputing the minimum each round.
- **JMI:** the extra relevance term adds a constant per candidate on top of the
  reference sum. It matters most in the first few rounds, while `S` is small. It can
  change the order of features whose joint terms are close. `return_scores=True`
  returns these cumulative scores.

None of these differences are bugs. They are documented here so that results can be
compared with other implementations.

## Interactions

Greedy MI criteria start from `I(X; Y)`, so a pair that is only informative jointly
(XOR) is never picked. `pairwise_interaction_information(X, y)` returns
`S[i, j] = I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)` in nats, with a zero diagonal. It is
positive for synergy and negative for redundancy. It uses the same binning, bias
correction and `discrete_features` options as the other functions. It costs
`p (p - 1) / 2` joint MI evaluations: for p=30, about 0.03 s at n=2e3 and 0.3 s at
n=2e4. `candidates=` restricts the screen to pairs within the given columns.

```python
import numpy as np
from pymutualinfo import pairwise_interaction_information, select_features_by_mutual_information

relevance = select_features_by_mutual_information(X, y)
synergy = pairwise_interaction_information(X, y)
ranking = np.argsort(-np.maximum(relevance, synergy.max(axis=1)))
```

