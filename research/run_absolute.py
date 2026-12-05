"""Absolute-error benchmark against exact MI.

Bivariate model: ``Z, Y`` standard normal with correlation ``rho``; the feature
is ``marginal(Z)`` for every marginal in :data:`research.datasets.MARGINALS`.
Strictly increasing marginals share the truth ``-0.5 log(1 - rho^2)``; marginals
with point masses get their exact truth from :mod:`research.truth`. The target
is ``Y`` itself, a skewed monotone transform of it (same truth) or ``Y`` above
its 70% quantile.

A second, discrete suite uses k-ary symmetric channels, where every binning
rule keeps the integer labels and only the bias correction matters.

Usage::

    python -m research.run_absolute --preset ci|full
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .datasets import MARGINALS
from .estimators import H, KSGEstimator, DVEstimator, LEGACY
from .truth import AdditiveModel

RESULTS = Path(__file__).parent / "results"

ESTIMATORS = [
    LEGACY,
    H("fd", max_categories=64, label="fd+ints/shuffle"),
    H("doane", max_categories=64),
    H("sturges", max_categories=64),
    H("scott", max_categories=64),
    H("mad", max_categories=64),
    H("knuth", max_categories=64),
    H("shimazaki", max_categories=64),
    H("uniform", "cbrt", max_categories=64),
    H("quantile", "cbrt", max_categories=64),
    H("hybrid", "half_cbrt", max_categories=64),
    H("hybrid", "cbrt", max_categories=64),
    H("hybrid", "2cbrt", max_categories=64),
    H("hybrid", "sqrt", max_categories=64),
    H("hybrid", "half_cbrt", correction="miller_madow", label="hybrid[half_cbrt]/miller_madow"),
    H("hybrid", "half_cbrt", correction="auto", max_categories=32, label="hybrid[half_cbrt]/auto (proposed)"),
    H("hybrid", "cbrt", correction="miller_madow", max_categories=64),
    H("hybrid", "2cbrt", correction="miller_madow", max_categories=64),
    H("hybrid", "sqrt", correction="miller_madow", max_categories=64),
    H("hybrid", "cbrt", correction="shuffle_mean", max_categories=64),
    H("hybrid", "cbrt", correction="none", max_categories=64),
    H("hybrid", "cbrt", correction="grassberger", max_categories=64),
]

#: Estimators of the --suite accurate run (absolute values; written as a summary).
ACCURATE = [
    H("hybrid", "half_cbrt", correction="auto", max_categories=32, label="default (half_cbrt, auto)"),
    H("hybrid", "accurate", correction="auto", max_categories=32, label="accurate, auto"),
    H("hybrid", "accurate", correction="miller_madow", max_categories=32, label="accurate, miller_madow"),
    H("hybrid", "cbrt", correction="auto", max_categories=32, label="cbrt, auto"),
    H("hybrid", "2cbrt", correction="auto", max_categories=32, label="2cbrt, auto"),
]

PRESETS = {
    "ci": dict(ns=[500, 5000], rhos=[0.0, 0.6], seeds=range(3), targets=["continuous", "binary"], ksg_max_n=5000),
    "full": dict(
        ns=[200, 1000, 5000, 20000, 100000],
        rhos=[0.0, 0.3, 0.6, 0.9],
        seeds=range(12),
        targets=["continuous", "skewed", "binary"],
        ksg_max_n=20000,
    ),
}

_TRUTH: dict = {}


def truth_for(rho: float, target: str) -> dict[str, float]:
    key = (rho, target)
    if key not in _TRUTH:
        out = {}
        if rho == 0.0:
            out = {m: 0.0 for m in MARGINALS}
        else:
            model = AdditiveModel(np.array([rho / np.sqrt(1 - rho**2)]), ["linear"], sigma=1.0)
            thr = model.class_thresholds([0.7]) if target == "binary" else None
            for name, m in MARGINALS.items():
                if thr is None:
                    out[name] = model.mi_continuous(0, cells=m.cells(), zero_inflation=m.zero_inflation)
                else:
                    out[name] = model.mi_classes(0, thr, cells=m.cells(), zero_inflation=m.zero_inflation)
        _TRUTH[key] = out
    return _TRUTH[key]


def run_task(n: int, rho: float, target: str, seed: int, ksg_max_n: int, suite: str = "main"):
    rng = np.random.default_rng(10_000 + seed)
    z = rng.standard_normal(n)
    y_lat = rho * z + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    names = list(MARGINALS)
    X = np.column_stack([MARGINALS[m].apply(z, rng) for m in names])
    if target == "continuous":
        y, tt = y_lat, "continuous"
    elif target == "skewed":
        y, tt = np.exp(2.0 * y_lat), "continuous"
    else:
        y, tt = (y_lat > np.quantile(y_lat, 0.7)).astype(np.int64), "binary"
    # The empirical 70% threshold differs slightly from the population one; the
    # truth uses the population threshold (difference is O(1/sqrt(n)) in the cut).
    truth = truth_for(rho, target)
    ests = list(ESTIMATORS if suite == "main" else ACCURATE)
    if n <= ksg_max_n:
        ests += [KSGEstimator(), KSGEstimator(on_ranks=True)]
    if tt == "continuous" and suite == "main":
        ests.append(DVEstimator())
    rows = []
    for est in ests:
        t0 = time.perf_counter()
        s = est(X, y, tt)
        dt = time.perf_counter() - t0
        for j, m in enumerate(names):
            rows.append(dict(n=n, rho=rho, target=target, seed=seed, estimator=est.name,
                             marginal=m, truth=truth[m], estimate=float(s[j]), seconds=dt / len(names)))
    return rows


def run_channels(seeds=range(20)):
    """k-ary symmetric channel: X uniform on k symbols, Y = X w.p. 1-e else another symbol."""
    from .estimators import H as _H

    ests = [_H(correction=c, label=c) for c in ["none", "shuffle", "shuffle_mean", "miller_madow", "auto", "grassberger", "chao_shen", "expected"]]
    rows = []
    for k in [2, 8, 32]:
        for e in [0.1, 0.5]:
            truth = np.log(k) + (1 - e) * np.log(1 - e) + e * np.log(e / (k - 1))
            for n in [100, 1000, 10000]:
                for seed in seeds:
                    rng = np.random.default_rng(seed)
                    x = rng.integers(0, k, n)
                    flip = rng.random(n) < e
                    other = (x + rng.integers(1, k, n)) % k if k > 1 else x
                    y = np.where(flip, other, x)
                    for est in ests:
                        s = est(x[:, None].astype(float), y, "classification")[0]
                        rows.append(dict(k=k, e=e, n=n, seed=seed, estimator=est.name, truth=truth, estimate=s))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=sorted(PRESETS))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--suite", default="main", choices=["main", "accurate"])
    args = ap.parse_args(argv)
    cfg = PRESETS[args.preset]
    for rho in cfg["rhos"]:
        for t in cfg["targets"]:
            truth_for(rho, t)
    tasks = [(n, rho, t, s, cfg["ksg_max_n"], args.suite) for n in cfg["ns"] for rho in cfg["rhos"] for t in cfg["targets"] for s in cfg["seeds"]]
    tasks.sort(key=lambda t: -t[0])
    t0 = time.perf_counter()
    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_task)(*t) for t in tasks)
    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame([r for rs in out for r in rs])
    if args.suite == "accurate":
        # Summary only: bias and RMSE per estimator, n and rho.
        df["error"] = df.estimate - df.truth
        summary = df.groupby(["estimator", "n", "rho"]).error.agg(
            bias="mean", rmse=lambda v: float(np.sqrt(np.mean(np.square(v))))
        )
        summary.reset_index().to_csv(RESULTS / f"absolute_accurate_{args.preset}.csv", index=False)
        print(f"{len(tasks)} tasks in {time.perf_counter() - t0:.0f}s")
        return
    df.to_csv(RESULTS / f"absolute_{args.preset}.csv.gz", index=False)
    seeds = range(5) if args.preset == "ci" else range(30)
    pd.DataFrame(run_channels(seeds)).to_csv(RESULTS / f"channels_{args.preset}.csv.gz", index=False)
    print(f"{len(tasks)} tasks in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
