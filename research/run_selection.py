"""Selection benchmark for the rankers (MI ranking, mRMR, CMIM, JMI).

Datasets come from :func:`research.datasets.make_dataset` with a noisy
redundant copy of every linear source, so a good selector should cover many
distinct sources in its first picks instead of picking copies. Metrics over
the first ``k = n_sources`` selected features:

* ``coverage``: distinct informative sources among them / ``k``;
* ``weighted_coverage``: true MI of the distinct sources covered, relative to
  the best achievable (the ``k`` most informative sources);
* ``precision``: share of selected features that carry any signal.

Usage::

    python -m research.run_selection --preset ci|full
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pymutualinfo import (
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)

from .datasets import make_dataset

RESULTS = Path(__file__).parent / "results"

CONFIGS = {
    "fd/shuffle (current)": dict(binning="fd", bias_correction="shuffle"),
    "hybrid[cbrt]/shuffle": dict(binning="hybrid", n_bins="cbrt", bias_correction="shuffle"),
    "hybrid[cbrt]/miller_madow": dict(binning="hybrid", n_bins="cbrt", bias_correction="miller_madow"),
    "hybrid[half_cbrt]/shuffle": dict(binning="hybrid", n_bins="half_cbrt", bias_correction="shuffle"),
    "hybrid[half_cbrt]/miller_madow": dict(binning="hybrid", n_bins="half_cbrt", bias_correction="miller_madow"),
    "quantile[cbrt]/miller_madow": dict(binning="quantile", n_bins="cbrt", bias_correction="miller_madow"),
    "hybrid[half_cbrt]/shuffle_mean": dict(binning="hybrid", n_bins="half_cbrt", bias_correction="shuffle_mean"),
    "hybrid[half_cbrt]/auto (proposed)": dict(binning="hybrid", n_bins="half_cbrt", bias_correction="auto"),
}

RANKERS = {
    "mi": lambda X, y, tt, kw: np.argsort(-select_features_by_mutual_information(X, y, target_type=tt, **kw), kind="stable"),
    "mrmr": lambda X, y, tt, kw: select_features_by_mrmr(X, y, target_type=tt, **kw),
    "cmim": lambda X, y, tt, kw: select_features_by_cmim(X, y, target_type=tt, **kw),
    "jmi": lambda X, y, tt, kw: select_features_by_jmi(X, y, target_type=tt, **kw),
}

PRESETS = {
    "ci": dict(scenarios=["mixed_linear"], targets=["continuous", "binary"], ns=[1000], seeds=range(2)),
    "full": dict(
        scenarios=["gauss_linear", "mixed_linear", "mixed_nonlinear"],
        targets=["continuous", "binary"],
        ns=[500, 2000, 10000],
        seeds=range(8),
    ),
}


def selection_metrics(ranking, ds, k):
    source_mi = {}
    for j in range(len(ds.truth)):
        s = ds.source[j]
        if s >= 0 and not ds.redundant[j]:
            source_mi[s] = max(source_mi.get(s, 0.0), ds.truth[j])
    picked = [int(j) for j in ranking[:k]]
    covered = {int(ds.source[j]) for j in picked if ds.source[j] >= 0 and ds.truth[j] > 0}
    best = np.sort(np.array(list(source_mi.values())))[::-1][:k].sum()
    return dict(
        coverage=len(covered) / k,
        weighted_coverage=sum(source_mi.get(s, 0.0) for s in covered) / best,
        precision=float(np.mean([ds.truth[j] > 0 for j in picked])),
    )


def run_task(scenario, target, n, seed):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ds = make_dataset(scenario, n, seed, target=target, n_sources=10, n_noise=12, p_redundant=1.0)
    k = 10
    rows = []
    for cname, kw in CONFIGS.items():
        for rname, fn in RANKERS.items():
            t0 = time.perf_counter()
            ranking = fn(ds.X, ds.y, ds.target_type, kw)
            m = selection_metrics(ranking, ds, k)
            m.update(scenario=scenario, target=target, n=n, seed=seed, config=cname, ranker=rname,
                     seconds=time.perf_counter() - t0)
            rows.append(m)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=sorted(PRESETS))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)
    cfg = PRESETS[args.preset]
    tasks = [(sc, t, n, s) for sc in cfg["scenarios"] for t in cfg["targets"] for n in cfg["ns"] for s in cfg["seeds"]]
    tasks.sort(key=lambda t: -t[2])
    t0 = time.perf_counter()
    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_task)(*t) for t in tasks)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame([r for rs in out for r in rs]).to_csv(RESULTS / f"selection_{args.preset}.csv.gz", index=False)
    print(f"{len(tasks)} tasks in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
