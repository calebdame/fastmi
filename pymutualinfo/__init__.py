"""Fast mutual information utilities."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

from .encoding import encode_features
from .utils import discretize
from .mutual_information import (
    select_features_by_mutual_information,
    pairwise_mutual_information,
    select_features_by_mrmr,
)
from .feature_selection import (
    select_features_by_cmim,
    select_features_by_jmi,
    pairwise_interaction_information,
)

try:
    __version__ = _version("pymutualinfo")
except _PackageNotFoundError:  # running from a source checkout
    __version__ = "0.3.0"

_SELECTORS = {"FastMISelector", "MRMRSelector", "CMIMSelector", "JMISelector"}


def __getattr__(name):
    # The scikit-learn selectors are loaded on first use so that importing
    # pymutualinfo (including in every worker process of a parallel run) does not
    # import scikit-learn.
    if name in _SELECTORS:
        from . import sklearn as _sklearn

        return getattr(_sklearn, name)
    raise AttributeError(f"module 'pymutualinfo' has no attribute {name!r}")

__all__ = [
    "encode_features",
    "discretize",
    "select_features_by_mutual_information",
    "pairwise_mutual_information",
    "select_features_by_mrmr",
    "select_features_by_cmim",
    "select_features_by_jmi",
    "pairwise_interaction_information",
    "FastMISelector",
    "MRMRSelector",
    "CMIMSelector",
    "JMISelector",
]
