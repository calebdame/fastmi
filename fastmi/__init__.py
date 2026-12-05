"""Deprecated alias of :mod:`pymutualinfo`.

The import package ``fastmi`` (version 0.2.0) was renamed to ``pymutualinfo`` in 0.3.0.
``import fastmi`` and ``from fastmi.<module> import ...`` keep working but
emit a :class:`DeprecationWarning`; this alias will be removed in a future
release. Replace ``fastmi`` with ``pymutualinfo`` in your imports.
"""

import warnings

warnings.warn(
    "The 'fastmi' package has been renamed to 'pymutualinfo'; 'import fastmi' is "
    "deprecated and will be removed in a future release. Use 'import pymutualinfo' "
    "instead.",
    DeprecationWarning,
    stacklevel=2,
)

import pymutualinfo as _pkg  # noqa: E402
from pymutualinfo import __all__, __version__  # noqa: E402,F401

# Re-export the public API. The scikit-learn selectors stay lazy (resolved by
# __getattr__ below) so that importing the alias does not import scikit-learn.
globals().update(
    {name: getattr(_pkg, name) for name in __all__ if name not in _pkg._SELECTORS}
)


def __getattr__(name):
    # Delegates the lazily loaded scikit-learn selectors (and anything else
    # not re-exported above) to pymutualinfo.
    return getattr(_pkg, name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
