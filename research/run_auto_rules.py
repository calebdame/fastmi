"""Compare rules for bias_correction="auto" (pymutualinfo.mutual_information.AUTO_RULE).

For each rule:
* ranking quality on the main benchmark (research.run_ranking datasets);
* source coverage and run time of CMIM and mRMR (research.run_selection datasets);
* RMSE on the 8-symbol symmetric channel at n=100 (error 0.2);
* CMIM time on the nonlinear-reg dataset of benchmarks/compare_sklearn.py at n=2e4.

Usage::

    python -m research.run_auto_rules --preset ci|full
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

RESULTS = Path(__file__).parent / "results"
RULES = ["occupied:5", "blend:2:6", "blend:3:8", "blend:3:12"]


def ranking_task(rule, scenario, target, n, seed):
    import pymutualinfo.mutual_information as mi
    from pymutualinfo import select_features_by_cmim, select_features_by_mrmr

    from .datasets import make_dataset
    from .estimators import H
    from .run_ranking import ranking_metrics
    from .run_selection import selection_metrics

    mi.AUTO_RULE = rule
    ds = make_dataset(scenario, n, seed, target=target)
    est = H("hybrid", "half_cbrt", correction="auto", max_categories=32)
    row = dict(rule=rule, scenario=scenario, target=target, n=n, seed=seed)
    row.update(ranking_metrics(est(ds.X, ds.y, ds.target_type), ds.truth))
    sel = make_dataset(scenario, n, seed, target=target, n_sources=10, n_noise=12, p_redundant=1.0)
    for name, fn in [("cmim", select_features_by_cmim), ("mrmr", select_features_by_mrmr)]:
        t0 = time.perf_counter()
        ranking = fn(sel.X, sel.y, target_type=sel.target_type)
        row[f"{name}_seconds"] = time.perf_counter() - t0
        row[f"{name}_coverage"] = selection_metrics(ranking, sel, 10)["weighted_coverage"]
    return row


def channel_rmse(rule, seeds):
    import pymutualinfo.mutual_information as mi
    from pymutualinfo.mutual_information import _mi_discrete

    mi.AUTO_RULE = rule
    k, e, n = 8, 0.2, 100
    truth = np.log(k) + (1 - e) * np.log(1 - e) + e * np.log(e / (k - 1))
    errs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x = rng.integers(0, k, n)
        flip = rng.random(n) < e
        y = np.where(flip, (x + rng.integers(1, k, n)) % k, x)
        errs.append(_mi_discrete(x, y, correction="auto") / n - truth)
    return float(np.sqrt(np.mean(np.square(errs))))


def cmim_time(rule, n):
    import pymutualinfo.mutual_information as mi
    from pymutualinfo import select_features_by_cmim

    mi.AUTO_RULE = rule
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 30))
    X[:, 5] = X[:, 0] + 0.1 * rng.normal(size=n)
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + np.abs(X[:, 2]) + X[:, 3] * X[:, 4] + 0.3 * rng.normal(size=n)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        select_features_by_cmim(X, y, target_type="continuous")
        times.append(time.perf_counter() - t0)
    return min(times)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=["ci", "full"])
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    full = args.preset == "full"
    tasks = [(r, sc, tg, n, s) for r in RULES for sc in ("mixed_linear", "mixed_nonlinear")
             for tg in ("continuous", "binary") for n in ([300, 1000, 3000, 10000] if full else [500])
             for s in range(5 if full else 1)]
    rows = Parallel(n_jobs=args.jobs)(delayed(ranking_task)(*t) for t in tasks)
    rank = pd.DataFrame(rows)
    summary = rank.groupby("rule")[["spearman", "precision_at_k", "cmim_coverage", "mrmr_coverage",
                                    "cmim_seconds", "mrmr_seconds"]].mean()
    summary["channel8_n100_rmse"] = [channel_rmse(r, range(300 if full else 30)) for r in summary.index]
    summary["cmim_nonlinear_reg_seconds"] = [cmim_time(r, 20_000 if full else 2_000) for r in summary.index]
    RESULTS.mkdir(exist_ok=True)
    summary.reset_index().to_csv(RESULTS / f"auto_rules_{args.preset}.csv", index=False)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
