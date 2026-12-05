"""Property-based tests for low-level helpers."""

import numpy as np
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays

from pymutualinfo.feature_selection import _encode_pair, select_features_by_jmi
from pymutualinfo.feature_selection import select_features_by_cmim
from pymutualinfo.mutual_information import _mi_discrete, _mi_discrete_counter
from pymutualinfo.utils import discretize

_labels = st.one_of(
    st.integers(-50, 50),
    st.sampled_from([0.1, 0.25, 0.5, 0.75, 1.5, -2.5]),
)


@st.composite
def _pairs(draw):
    n = draw(st.integers(1, 60))
    a = draw(arrays(np.float64, n, elements=_labels))
    b = draw(arrays(np.float64, n, elements=_labels))
    return a, b


@given(_pairs())
def test_encode_pair_is_injective(pair):
    a, b = pair
    encoded = _encode_pair(a, b)
    assert encoded.shape == a.shape
    assert len(np.unique(encoded)) == len(set(zip(a.tolist(), b.tolist())))


@given(_pairs())
def test_vectorized_mi_matches_counter_reference(pair):
    a, b = pair
    assert np.isclose(_mi_discrete(a, b), _mi_discrete_counter(a, b))


@settings(max_examples=50)
@given(arrays(np.float64, st.integers(2, 200), elements=st.floats(-1e6, 1e6)))
def test_discretize_returns_same_length_and_is_deterministic(values):
    first = discretize(values)
    second = discretize(values)
    assert first.shape == values.shape
    assert np.array_equal(first, second)


def _relabel_dataset():
    rng = np.random.default_rng(0)
    n = 300
    x1 = rng.integers(0, 3, n)
    x2 = rng.integers(0, 3, n)
    x3 = rng.integers(0, 3, n)
    y = ((x1 + x2) % 3 == 0).astype(int)
    return np.column_stack([x1, x2, x3]).astype(float), y


def test_jmi_scores_are_invariant_to_relabelling_features():
    X, y = _relabel_dataset()
    _, base = select_features_by_jmi(X, y, return_scores=True)
    # Negative labels and few-valued non-integer labels used to collide or be
    # truncated in _encode_pair.
    shifted = np.column_stack([X[:, 0] - 5, X[:, 1] * 0.25, X[:, 2]])
    _, moved = select_features_by_jmi(shifted, y, return_scores=True)
    assert np.allclose(base, moved)


def test_cmim_ranking_is_invariant_to_relabelling_features():
    X, y = _relabel_dataset()
    base = select_features_by_cmim(X, y)
    shifted = np.column_stack([X[:, 0] - 5, X[:, 1] * 0.25, X[:, 2]])
    assert tuple(select_features_by_cmim(shifted, y)) == tuple(base)
