"""The deprecated ``fast_mi`` alias keeps old imports working."""

import importlib
import subprocess
import sys

import pytest

import pymutualinfo


def _fresh_import(name):
    for mod in [m for m in sys.modules if m == "fast_mi" or m.startswith("fast_mi.")]:
        del sys.modules[mod]
    return importlib.import_module(name)


def test_import_fast_mi_warns_and_reexports():
    with pytest.warns(DeprecationWarning, match="renamed to 'pymutualinfo'"):
        fast_mi = _fresh_import("fast_mi")
    assert fast_mi.__all__ == pymutualinfo.__all__
    assert fast_mi.__version__ == pymutualinfo.__version__
    for name in pymutualinfo.__all__:
        assert getattr(fast_mi, name) is getattr(pymutualinfo, name)


def test_fast_mi_submodules_are_fastmi_modules():
    with pytest.warns(DeprecationWarning):
        _fresh_import("fast_mi")
    from fast_mi.mutual_information import select_features_by_mutual_information
    from fast_mi.sklearn import MRMRSelector
    import fast_mi.utils

    assert select_features_by_mutual_information is pymutualinfo.select_features_by_mutual_information
    assert MRMRSelector is pymutualinfo.MRMRSelector
    assert fast_mi.utils is pymutualinfo.utils


def test_fast_mi_alias_does_not_import_scikit_learn():
    code = (
        "import sys, warnings; warnings.simplefilter('ignore'); import fast_mi; "
        "print('sklearn' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "False"
