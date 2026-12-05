# Utility Functions

The `pymutualinfo.utils` module contains small helpers used throughout the package.

## `discretize`

```python
discretize(
    values: np.ndarray,
    method: str = "fd",
    n_bins: int | str | None = None,
    *,
    max_bins: int | str | None = None,
    max_categories: int | None = None,
) -> np.ndarray
```

Transforms a numeric array into discrete labels. With the default `"fd"` rule it uses Freedman–Diaconis bin widths; integer-valued arrays are returned unchanged, as are arrays for which the suggested number of bins would be at least the number of unique values. The other rules (`pymutualinfo.binning.METHODS`, described under "Estimator options" in `mutual_information.md`) always return integer labels. `max_bins` caps the equal-width rules; integer-valued input with at most `max_categories` distinct values is returned unchanged. The result is deterministic.

### Parameters

| Name | Type | Description |
|------|------|-------------|
| `values` | `numpy.ndarray` | Array of continuous values. |

### Returns

A NumPy array of integer bin labels in `[0, n_bins)` (or `values` itself when discretization is unnecessary).

### Example

```python
import numpy as np
from pymutualinfo.utils import discretize

arr = np.random.normal(size=100)
result = discretize(arr)
```

`result` now contains integer bin numbers suitable for computing discrete mutual information.

