import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from pymutualinfo.sklearn import (
    FastMISelector,
    MRMRSelector,
    CMIMSelector,
    JMISelector,
)


def _make_dataset():
    rng = np.random.RandomState(0)
    n = 200
    x1 = rng.randint(0, 5, size=n)
    x2 = x1.copy()
    x3 = rng.randint(0, 5, size=n)
    target = ((x1 > 2) | (x3 > 2)).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    return df, target


@pytest.mark.parametrize(
    "selector_cls",
    [FastMISelector, MRMRSelector, CMIMSelector, JMISelector],
)
def test_pipeline_integration(selector_cls):
    X, y = _make_dataset()
    selector = selector_cls(k_features=2, target_type="binary", n_jobs=1)
    pipe = Pipeline([("sel", selector), ("clf", LogisticRegression())])
    pipe.fit(X, y)
    transformed = pipe.named_steps["sel"].transform(X)
    assert transformed.shape[1] == 2
    preds = pipe.predict(X)
    assert preds.shape == y.shape


@pytest.mark.parametrize(
    "selector_cls",
    [FastMISelector, MRMRSelector, CMIMSelector, JMISelector],
)
def test_selectors_clone_and_round_trip_params(selector_cls):
    from sklearn.base import clone

    selector = selector_cls(k_features=1, target_type="binary")
    cloned = clone(selector)
    assert cloned.get_params() == selector.get_params()


def test_transform_before_fit_raises():
    X, _ = _make_dataset()
    with pytest.raises(RuntimeError):
        FastMISelector().transform(X)


def test_transform_numpy_and_default_k():
    X, y = _make_dataset()
    selector = FastMISelector(target_type="binary").fit(X.to_numpy(), y)
    assert selector.k_features_ == 3
    out = selector.transform(X.to_numpy())
    assert out.shape == (len(X), 3)
    assert np.array_equal(out[:, 0], X.to_numpy()[:, selector.ranking_[0]])


def test_cmim_selector_warns_when_thresholds_leave_fewer_than_k():
    X, y = _make_dataset()
    selector = CMIMSelector(k_features=3, target_type="binary", min_relevance=10.0)
    with pytest.warns(UserWarning, match="k_features=3"):
        selector.fit(X, y)
    assert selector.k_features_ == len(selector.ranking_) < 3
    assert selector.transform(X).shape[1] == selector.k_features_


def test_n_features_in_and_feature_names_out_with_dataframe():
    X, y = _make_dataset()
    selector = MRMRSelector(k_features=2, target_type="binary").fit(X, y)
    assert selector.n_features_in_ == 3
    assert selector.feature_names_in_.tolist() == ["x1", "x2", "x3"]
    names = selector.get_feature_names_out()
    assert names.tolist() == X.columns[selector.ranking_[:2]].tolist()
    assert selector.transform(X).columns.tolist() == names.tolist()


def test_feature_names_out_with_numpy_and_explicit_names():
    X, y = _make_dataset()
    selector = FastMISelector(k_features=1, target_type="binary").fit(X.to_numpy(), y)
    assert not hasattr(selector, "feature_names_in_")
    assert selector.get_feature_names_out().tolist() == [f"x{selector.ranking_[0]}"]
    out = selector.get_feature_names_out(["a", "b", "c"])
    assert out.tolist() == [["a", "b", "c"][selector.ranking_[0]]]
    with pytest.raises(ValueError):
        selector.get_feature_names_out(["a"])


def test_transform_rejects_wrong_number_of_features():
    X, y = _make_dataset()
    selector = FastMISelector(target_type="binary").fit(X, y)
    with pytest.raises(ValueError, match="fitted with 3"):
        selector.transform(X.iloc[:, :2])


def test_pipeline_set_output_pandas_uses_feature_names():
    X, y = _make_dataset()
    pipe = Pipeline([("sel", JMISelector(k_features=2, target_type="binary"))])
    pipe.set_output(transform="pandas")
    out = pipe.fit_transform(X, y)
    assert list(out.columns) == list(pipe.named_steps["sel"].get_feature_names_out())
