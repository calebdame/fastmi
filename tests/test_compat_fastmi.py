"""The deprecated ``fastmi`` alias keeps old imports working."""

import importlib
import subprocess
import sys

import pytest

import pymutualinfo


def _fresh_import(name):
    for mod in [m for m in sys.modules if m == "fastmi" or m.startswith("fastmi.")]:
        del sys.modules[mod]
    return importlib.import_module(name)


def test_import_fastmi_warns_and_reexports():
    with pytest.warns(DeprecationWarning, match="renamed to 'pymutualinfo'"):
        fastmi = _fresh_import("fastmi")
    assert fastmi.__all__ == pymutualinfo.__all__
    assert fastmi.__version__ == pymutualinfo.__version__
    for name in pymutualinfo.__all__:
        assert getattr(fastmi, name) is getattr(pymutualinfo, name)


def test_fastmi_submodules_are_fastmi_modules():
    with pytest.warns(DeprecationWarning):
        _fresh_import("fastmi")
    from fastmi.mutual_information import select_features_by_mutual_information
    from fastmi.sklearn import MRMRSelector
    import fastmi.utils

    assert select_features_by_mutual_information is pymutualinfo.select_features_by_mutual_information
    assert MRMRSelector is pymutualinfo.MRMRSelector
    assert fastmi.utils is pymutualinfo.utils


def test_fastmi_alias_does_not_import_scikit_learn():
    code = (
        "import sys, warnings; warnings.simplefilter('ignore'); import fastmi; "
        "print('sklearn' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "False"
