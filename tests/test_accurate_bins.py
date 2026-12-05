"""The "accurate" bin-count rule for absolute MI values."""

import numpy as np

from pymutualinfo import select_features_by_mutual_information
from pymutualinfo.binning import BIN_COUNT_RULES, resolve_n_bins


def test_accurate_rule_bin_counts():
    assert "accurate" in BIN_COUNT_RULES
    assert resolve_n_bins(500, "accurate") == 8  # ceil(500 ** (1/3))
    assert resolve_n_bins(999, "accurate") == 10
    assert resolve_n_bins(1_000, "accurate") == 20  # ceil(2 * 1000 ** (1/3))
    assert resolve_n_bins(8_000, "accurate") == 40


def test_accurate_mode_reduces_strong_dependence_bias():
    rho = 0.9
    truth = -0.5 * np.log(1 - rho**2)
    rng = np.random.default_rng(0)
    n = 20_000
    z = rng.standard_normal(n)
    y = rho * z + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    X = np.column_stack([z, np.exp(z)])
    default = select_features_by_mutual_information(X, y, target_type="continuous")
    accurate = select_features_by_mutual_information(X, y, target_type="continuous", n_bins="accurate")
    assert np.all(np.abs(accurate - truth) < 0.5 * np.abs(default - truth))
    assert np.all(np.abs(accurate - truth) < 0.06)
    # Rank bins: monotone transforms still give identical scores.
    assert accurate[0] == accurate[1]
