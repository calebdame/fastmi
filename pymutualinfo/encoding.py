"""Utilities for encoding categorical features."""

from typing import Dict, Tuple
import pandas as pd
import numpy as np


def encode_features(
    features: pd.DataFrame | np.ndarray, method: str = "label"
) -> Tuple[np.ndarray, Dict[str, "LabelEncoder | Dict[str, float]"]]:
    """Encode categorical columns in *features* using the specified method.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Input feature matrix. Non-numeric columns will be encoded.
    method : {{"label", "frequency"}}, optional
        Encoding strategy.

    Returns
    -------
    numpy.ndarray
        Encoded feature matrix.
    dict
        Mapping from column names to encoders.
    """
    # scikit-learn is imported lazily: importing it costs about 0.3 s, which
    # every worker process of a parallel run would otherwise pay.
    from sklearn.exceptions import NotFittedError
    from sklearn.preprocessing import LabelEncoder

    encoders: Dict[str, "LabelEncoder | Dict[str, float]"] = {}

    if isinstance(features, np.ndarray):
        features = pd.DataFrame(features)

    if not isinstance(features, pd.DataFrame):
        raise ValueError("features must be a pandas DataFrame or NumPy array")

    # Work on a copy so the caller's frame is not mutated, and let pandas infer
    # numeric columns stored as ``object`` (e.g. from a mixed-type ndarray) so
    # they are not label-encoded by their string representation.
    features = features.copy().infer_objects()

    for column in features.select_dtypes(exclude=["number", "bool"]):
        if method == "label":
            le = LabelEncoder()
            try:
                features[column] = le.fit_transform(features[column].astype(str))
                encoders[column] = le
            except NotFittedError:
                continue
        elif method == "frequency":
            freq_map = (
                features[column].astype(str).value_counts(normalize=True).to_dict()
            )
            features[column] = features[column].astype(str).map(freq_map)
            encoders[column] = freq_map
        else:
            raise ValueError("method must be 'label' or 'frequency'")

    return features.to_numpy(), encoders
