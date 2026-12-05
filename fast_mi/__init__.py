"""Deprecated alias of :mod:`fastmi`.

The package was renamed from ``fast_mi`` to ``fastmi`` in version 0.2.0.
``import fast_mi`` and ``from fast_mi.<module> import ...`` keep working but
emit a :class:`DeprecationWarning`; this alias will be removed in a future
release. Replace ``fast_mi`` with ``fastmi`` in your imports.
"""

import warnings

warnings.warn(
    "The 'fast_mi' package has been renamed to 'fastmi'; 'import fast_mi' is "
    "deprecated and will be removed in a future release. Use 'import fastmi' "
    "instead.",
    DeprecationWarning,
    stacklevel=2,
)

import fastmi as _fastmi  # noqa: E402
from fastmi import __all__, __version__  # noqa: E402,F401

# Re-export the public API. The scikit-learn selectors stay lazy (resolved by
# __getattr__ below) so that importing the alias does not import scikit-learn.
globals().update(
    {name: getattr(_fastmi, name) for name in __all__ if name not in _fastmi._SELECTORS}
)


def __getattr__(name):
    # Delegates the lazily loaded scikit-learn selectors (and anything else
    # not re-exported above) to fastmi.
    return getattr(_fastmi, name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
