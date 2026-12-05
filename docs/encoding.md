# Encoding Utilities

The `pymutualinfo.encoding` module provides helpers for transforming categorical features into a numeric representation. These encodings are primarily used as a preprocessing step before computing mutual information scores.

## `encode_features`

```python
encode_features(features: pd.DataFrame | np.ndarray, method: str = "label") -> Tuple[np.ndarray, Dict[str, LabelEncoder | Dict[str, float]]]
```

Encodes all non-numeric columns in `features` using one of two strategies:

* `label` – uses scikit‑learn's `LabelEncoder` to convert each unique category to an integer value.
* `frequency` – replaces each category with its frequency in the column.

### Parameters

| Name | Type | Description |
|------|------|-------------|
| `features` | `pandas.DataFrame` or `numpy.ndarray` | The input feature matrix. Any non-numeric columns will be encoded. |
| `method` | `"label"` or `"frequency"` | Selects the encoding strategy. Defaults to `"label"`. |

### Returns

A tuple containing the encoded feature matrix and a mapping of column names to their corresponding encoders. When `method="frequency"`, the mapping contains dictionaries from category value to frequency. For `label` encoding, scikit‑learn `LabelEncoder` instances are returned.

### Example

```python
import pandas as pd
from pymutualinfo.encoding import encode_features

raw = pd.DataFrame({
    "color": ["red", "blue", "red"],
    "size": ["S", "M", "L"],
})
encoded, encoders = encode_features(raw, method="label")
```

After running the above code, `encoded` is a NumPy array containing numeric values for the categorical columns and `encoders` holds the mapping objects used to perform the transformation.

