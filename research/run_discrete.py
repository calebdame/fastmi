"""Discrete and mixed-cardinality benchmark with exact ground truth.

Corrections part: bias corrections against exact MI on small, sparse discrete
tables. ``channel`` is k-ary symmetric channels (uniform X); ``zipf`` is
Zipf-distributed categories with a class-dependent distribution
(``X | Y ~ Categorical(pi_y)``), the usual "many-level categorical vs class
label" case, with truth ``sum_y p(y) KL(pi_y || pi)``.

Ranking part: naive-Bayes datasets. The class ``Y`` is drawn first and every
feature is conditionally independent given ``Y``, so each feature's MI with ``Y``
is exact. Features mix nominal categorical columns with 2-200 levels (Zipf
frequencies, integer codes in arbitrary order) and continuous Gaussian columns
(``X | Y ~ N(mu_Y, 1)``, half of them exponentiated; truth by quadrature), plus
noise columns of both kinds. This stresses rankings across very different
cardinalities and small n.

Ordinal part: an ordinal integer feature ``round(c * n / 100 * exp(0.8 Z))``
with a Gaussian partner of correlation 0.6, scored with its values as
categories or as rank bins, against the exact MI.

Main-benchmark check: the default against integer columns always binned on the
ordinal-integer datasets of :mod:`research.run_ranking` (both through the public
API, so both clipped at 0).

Usage::

    python -m research.run_discrete --preset ci|full
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from pymutualinfo import select_features_by_mutual_information

from .run_ranking import ranking_metrics

RESULTS = Path(__file__).parent / "results"


def _entropy(p, axis=-1):
    p = np.asarray(p, dtype=float)
    return -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=axis)


def zipf_probs(k, a, rng=None):
    p = 1.0 / np.arange(1, k + 1) ** a
    if rng is not None:
        p = rng.permutation(p)
    return p / p.sum()


def nb_categorical(k, n_classes, strength, rng):
    """Class-conditional category distributions around a Zipf base."""
    base = zipf_probs(k, rng.uniform(0.0, 1.2), rng)
    if strength == 0:
        return np.tile(base, (n_classes, 1))
    logits = np.log(base)[None, :] + strength * rng.standard_normal((n_classes, k))
    pis = np.exp(logits - logits.max(axis=1, keepdims=True))
    return pis / pis.sum(axis=1, keepdims=True)


def nb_truth_categorical(pis, py):
    pi = py @ pis
    return float(_entropy(pi) - py @ _entropy(pis))


def nb_truth_gaussian(mus, py):
    x = np.linspace(-12, 12, 6001)
    dens = np.stack([stats.norm.pdf(x, m, 1.0) for m in mus])  # (C, X)
    joint = py[:, None] * dens
    px = joint.sum(0)
    post = joint / np.maximum(px, 1e-300)
    dx = x[1] - x[0]
    return float(_entropy(py) - np.sum(px * _entropy(post.T)) * dx)


def make_nb_dataset(n, seed, n_classes):
    rng = np.random.default_rng(seed)
    py = np.full(n_classes, 1.0 / n_classes)
    y = rng.choice(n_classes, size=n, p=py)
    cols, truth, is_cat = [], [], []
    for _ in range(24):  # categorical, informative or noise
        k = int(rng.choice([2, 3, 5, 10, 20, 50, 100, 200]))
        strength = 0.0 if rng.random() < 0.3 else rng.uniform(0.1, 1.2)
        pis = nb_categorical(k, n_classes, strength, rng)
        cum = np.cumsum(pis, axis=1)
        x = (rng.random(n)[:, None] > cum[y]).sum(axis=1)
        cols.append(x.astype(float))
        truth.append(nb_truth_categorical(pis, py))
        is_cat.append(True)
    for _ in range(12):  # continuous, informative or noise
        spread = 0.0 if rng.random() < 0.3 else rng.uniform(0.05, 1.0)
        mus = spread * rng.standard_normal(n_classes)
        x = rng.standard_normal(n) + mus[y]
        cols.append(np.exp(x) if rng.random() < 0.5 else x)
        truth.append(nb_truth_gaussian(mus, py))
        is_cat.append(False)
    truth = np.maximum(np.array(truth), 0.0)
    return np.column_stack(cols), y, np.where(truth < 1e-12, 0.0, truth), np.array(is_cat)


CORRECTIONS = [
    "none", "shuffle", "shuffle_mean", "miller_madow", "grassberger", "chao_shen",
    "jackknife", "expected",
]
#: Rules for bias_correction="auto" (see pymutualinfo.mutual_information.AUTO_RULE).
AUTO_RULES = ["occupied:5", "occupied:10", "cells:5", "blend:2:6", "blend:3:8", "blend:3:12", "blend:4:16"]


def correction_task(case, k, strength, n, seed):
    import pymutualinfo.mutual_information as mi
    from pymutualinfo.mutual_information import _mi_discrete

    rng = np.random.default_rng(seed)
    if case == "channel":
        eps = strength
        x = rng.integers(0, k, n)
        flip = rng.random(n) < eps
        y = np.where(flip, (x + rng.integers(1, k, n)) % k, x)
        truth = np.log(k) + (1 - eps) * np.log(1 - eps) + eps * np.log(eps / (k - 1))
    else:
        trng = np.random.default_rng(1000 + int(k * 10 + strength * 100))
        pis = nb_categorical(k, 2, strength, trng)
        truth = nb_truth_categorical(pis, np.array([0.5, 0.5]))
        y = rng.integers(0, 2, n)
        x = (rng.random(n)[:, None] > np.cumsum(pis, axis=1)[y]).sum(axis=1)
    rows = []
    for c in CORRECTIONS + [f"auto={r}" for r in AUTO_RULES]:
        if c == "expected" and n * k > 2e5:
            continue
        if c.startswith("auto="):
            mi.AUTO_RULE = c.split("=", 1)[1]
            est = _mi_discrete(x, y, correction="auto")
        else:
            est = _mi_discrete(x, y, correction=c)
        rows.append(dict(case=case, k=k, strength=strength, n=n, seed=seed, correction=c,
                         error=est / n - truth))
    mi.AUTO_RULE = "blend:3:8"
    return rows


#: name -> keyword arguments; "_cats" passes the true categorical mask,
#: "_numeric" passes an all-False mask (integer columns always binned).
RANK_CONFIGS = {
    "fd/shuffle (legacy)": dict(binning="fd", bias_correction="shuffle"),
    "default": dict(),
    "default, integer columns always binned": dict(_numeric=True),
    "default + discrete_features (oracle)": dict(_cats=True),
}
for _c in ["shuffle", "shuffle_mean", "miller_madow", "grassberger", "chao_shen", "jackknife"]:
    RANK_CONFIGS[f"oracle mask, {_c}"] = dict(_cats=True, bias_correction=_c)
for _r in AUTO_RULES:
    RANK_CONFIGS[f"oracle mask, auto={_r}"] = dict(_cats=True, _rule=_r)


def rank_task(n, seed, n_classes, with_ksg):
    import pymutualinfo.mutual_information as mi

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    X, y, truth, is_cat = make_nb_dataset(n, seed, n_classes)
    rows = []
    for name, kw in RANK_CONFIGS.items():
        kw = dict(kw)
        mi.AUTO_RULE = kw.pop("_rule", "blend:3:8")
        if kw.pop("_cats", False):
            kw["discrete_features"] = is_cat
        if kw.pop("_numeric", False):
            kw["discrete_features"] = np.zeros(X.shape[1], dtype=bool)
        t0 = time.perf_counter()
        s = select_features_by_mutual_information(X, y, target_type="classification", **kw)
        m = ranking_metrics(s, truth)
        m.update(n=n, seed=seed, n_classes=n_classes, estimator=name,
                 seconds=time.perf_counter() - t0)
        rows.append(m)
    if with_ksg:
        from sklearn.feature_selection import mutual_info_classif

        t0 = time.perf_counter()
        s = mutual_info_classif(X, y, discrete_features=is_cat, random_state=0)
        m = ranking_metrics(s, truth)
        m.update(n=n, seed=seed, n_classes=n_classes, estimator="sklearn (discrete_features set)",
                 seconds=time.perf_counter() - t0)
        rows.append(m)
    return rows


def ordinal_task(n, c, seed):
    """Estimate / truth of an ordinal integer column under each view."""
    rho = 0.6
    truth = -0.5 * np.log(1 - rho**2)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    y = rho * z + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    x = np.round(c * n / 100 * np.exp(0.8 * z))[:, None]
    kw = dict(target_type="continuous")
    raw = select_features_by_mutual_information(x, y, discrete_features=[0], **kw)[0]
    binned = select_features_by_mutual_information(x, y, discrete_features=False, **kw)[0]
    default = select_features_by_mutual_information(x, y, **kw)[0]
    return dict(n=n, c=c, seed=seed, distinct_share=len(np.unique(x)) / n,
                raw=raw / truth, rank_bins=binned / truth, default=default / truth)


def main_benchmark_task(scenario, target, n, seed):
    from .datasets import make_dataset

    ds = make_dataset(scenario, n, seed, target=target)
    rows = []
    for name, kw in [("default", {}), ("integer columns always binned", {"discrete_features": False})]:
        s = select_features_by_mutual_information(ds.X, ds.y, target_type=ds.target_type, **kw)
        m = ranking_metrics(s, ds.truth)
        m.update(scenario=scenario, target=target, n=n, seed=seed, estimator=name)
        rows.append(m)
    return rows


PRESETS = {
    "ci": dict(ns=[300, 3000], seeds=range(2), ord_seeds=range(2), corr_ns=[100, 1000], corr_seeds=range(3)),
    "full": dict(ns=[100, 300, 1000, 3000, 10000], seeds=range(12), ord_seeds=range(20),
                 corr_ns=[50, 100, 300, 1000, 3000], corr_seeds=range(40)),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=sorted(PRESETS))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    cfg = PRESETS[args.preset]
    t0 = time.perf_counter()
    corr_tasks = [("channel", k, e, n, s) for k in [2, 4, 8, 16, 32] for e in [0.05, 0.3, 0.7]
                  for n in cfg["corr_ns"] for s in cfg["corr_seeds"]]
    corr_tasks += [("zipf", k, st, n, s) for k in [5, 20, 100] for st in [0.0, 0.3, 1.0]
                   for n in cfg["corr_ns"] for s in cfg["corr_seeds"]]
    out = Parallel(n_jobs=args.jobs, batch_size=32)(delayed(correction_task)(*t) for t in corr_tasks)
    corr = pd.DataFrame([r for rs in out for r in rs])
    RESULTS.mkdir(exist_ok=True)
    rmse = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    corr.groupby(["case", "k", "strength", "n", "correction"]).error.agg(["mean", rmse]).rename(
        columns={"mean": "bias", "<lambda_0>": "rmse"}).reset_index().to_csv(
        RESULTS / f"discrete_corrections_{args.preset}.csv.gz", index=False)
    print(corr.pivot_table(index="correction", columns="case", values="error", aggfunc=rmse).round(3))
    tasks = [(n, s, c, n <= 3000) for n in cfg["ns"] for s in cfg["seeds"] for c in (2, 5)]
    out = Parallel(n_jobs=args.jobs)(delayed(rank_task)(*t) for t in tasks)
    rank = pd.DataFrame([r for rs in out for r in rs])
    RESULTS.mkdir(exist_ok=True)
    # Store means per configuration and n only; the raw rows are not needed.
    summary = rank.groupby(["estimator", "n"])[["spearman", "precision_at_k", "ndcg10", "seconds"]].mean()
    summary.reset_index().to_csv(RESULTS / f"discrete_rank_{args.preset}.csv", index=False)
    ordinal = pd.DataFrame([ordinal_task(n, c, s) for n in (300, 3000) for c in (0.3, 1, 3, 10, 30, 100)
                            for s in cfg["ord_seeds"]])
    ordinal.groupby(["n", "c"]).mean().drop(columns="seed").reset_index().to_csv(
        RESULTS / f"discrete_ordinal_{args.preset}.csv", index=False)
    main_tasks = [(sc, tg, n, s) for sc in ("mixed_linear", "mixed_nonlinear") for tg in ("continuous", "binary")
                  for n in cfg["ns"][1:] for s in cfg["seeds"]]
    out = Parallel(n_jobs=args.jobs)(delayed(main_benchmark_task)(*t) for t in main_tasks)
    main_rows = pd.DataFrame([r for rs in out for r in rs])
    main_rows.groupby(["estimator", "n"])[["spearman", "precision_at_k"]].mean().reset_index().to_csv(
        RESULTS / f"discrete_mainbench_{args.preset}.csv", index=False)
    print(main_rows.groupby("estimator")[["spearman", "precision_at_k"]].mean().round(4))
    print(rank.pivot_table(index="estimator", columns="n", values="spearman").round(3))
    print(ordinal.groupby(["n", "c"])[["distinct_share", "raw", "rank_bins", "default"]].mean().round(2))
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
