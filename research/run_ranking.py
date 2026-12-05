"""Ranking benchmark: how well do estimated MI scores order features by true MI?

Usage::

    python -m research.run_ranking --preset ci      # about a minute
    python -m research.run_ranking --preset full    # about 10 minutes on 14 cores

    python -m research.run_ranking --preset full --suite ksweep  # bin-count sweep

Writes ``research/results/ranking_<preset>.csv.gz`` (one row per dataset and
estimator) and ``research/results/marginal_<preset>.csv.gz`` (estimate and truth
of every feature with truth > 0.01, with its marginal).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kendalltau, spearmanr

from .datasets import make_dataset
from .estimators import BINNING_VARIANTS, CORRECTION_VARIANTS, REFERENCE, DVEstimator, H

KSWEEP = [
    H("hybrid", f"{c}cbrt", correction=corr, max_categories=64)
    for c in (0.35, 0.5, 0.7, 1.0, 1.4)
    for corr in ("miller_madow", "shuffle", "shuffle_mean")
] + [
    H("hybrid", k, correction="miller_madow", max_categories=64) for k in (4, 6, 10, 12)
] + [
    H("hybrid", "sturges", correction="miller_madow", max_categories=64),
    H("hybrid", "half_cbrt", correction="miller_madow"),
    H("hybrid", "half_cbrt", correction="shuffle_mean"),
    H("quantile", "half_cbrt", correction="miller_madow"),
]

RESULTS = Path(__file__).parent / "results"

PRESETS = {
    "ci": dict(
        scenarios=["gauss_linear", "mixed_nonlinear"],
        targets=["continuous", "binary"],
        ns=[500, 3000],
        seeds=range(3),
        ksg_max_n=3000,
    ),
    "full": dict(
        scenarios=["gauss_linear", "mixed_linear", "mixed_nonlinear", "heavy_tails"],
        targets=["continuous", "binary", "skewed", "multiclass"],
        ns=[300, 1000, 3000, 10000, 30000],
        seeds=range(10),
        ksg_max_n=30000,
    ),
}


def ranking_metrics(score: np.ndarray, truth: np.ndarray) -> dict:
    relevant = truth > 0
    k = int(relevant.sum())
    order = np.argsort(-score, kind="stable")
    true_order = np.argsort(-truth, kind="stable")
    top10 = min(10, k)
    gains = truth[order[:10]]
    ideal = np.sort(truth)[::-1][:10]
    disc = 1.0 / np.log2(np.arange(2, 12))
    inf_mask = relevant
    return {
        "spearman": spearmanr(score, truth)[0],
        "kendall": kendalltau(score, truth)[0],
        "spearman_informative": spearmanr(score[inf_mask], truth[inf_mask])[0],
        "precision_at_k": relevant[order[:k]].mean(),
        "top10_overlap": len(set(order[:top10]) & set(true_order[:top10])) / top10,
        "ndcg10": float(np.sum(gains * disc[: len(gains)]) / np.sum(ideal * disc[: len(ideal)])),
    }


def run_task(scenario: str, target: str, n: int, seed: int, ksg_max_n: int, suite: str = "main"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ds = make_dataset(scenario, n, seed, target=target)
    if suite == "ksweep":
        estimators = list(KSWEEP)
    else:
        estimators = list(BINNING_VARIANTS) + list(CORRECTION_VARIANTS)
        if n <= ksg_max_n:
            estimators += list(REFERENCE)
        if ds.target_type == "continuous":
            estimators.append(DVEstimator())
    rows, marg_rows = [], []
    for est in estimators:
        t0 = time.perf_counter()
        score = np.asarray(est(ds.X, ds.y, ds.target_type), dtype=float)
        elapsed = time.perf_counter() - t0
        m = ranking_metrics(score, ds.truth)
        informative = ds.truth > 0
        m.update(
            scenario=scenario,
            target=target,
            n=n,
            seed=seed,
            estimator=est.name,
            seconds=elapsed,
            p=ds.X.shape[1],
            # Absolute error over all features (meaningful for MI-valued scores only).
            mae=float(np.mean(np.abs(score - ds.truth))),
            bias_informative=float(np.mean(score[informative] - ds.truth[informative])),
            noise_mean=float(np.mean(score[~informative])),
            noise_sd=float(np.std(score[~informative])),
        )
        rows.append(m)
        strong = ds.truth > 0.01
        for j in np.flatnonzero(strong):
            marg_rows.append(
                dict(
                    scenario=scenario, target=target, n=n, seed=seed, estimator=est.name,
                    marginal=ds.marginal[j], truth=ds.truth[j], estimate=score[j],
                )
            )
    return rows, marg_rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=sorted(PRESETS))
    ap.add_argument("--suite", default="main", choices=["main", "ksweep"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)
    cfg = PRESETS[args.preset]
    tasks = [
        (sc, tg, n, seed, cfg["ksg_max_n"], args.suite)
        for sc in cfg["scenarios"]
        for tg in cfg["targets"]
        for n in cfg["ns"]
        for seed in cfg["seeds"]
    ]
    # Largest tasks first for better load balancing.
    tasks.sort(key=lambda t: -t[2])
    t0 = time.perf_counter()
    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_task)(*t) for t in tasks)
    rows = [r for rs, _ in out for r in rs]
    marg = [r for _, ms in out for r in ms]
    RESULTS.mkdir(exist_ok=True)
    tag = args.preset if args.suite == "main" else f"{args.suite}_{args.preset}"
    pd.DataFrame(rows).to_csv(RESULTS / f"ranking_{tag}.csv.gz", index=False)
    if args.suite == "main":
        pd.DataFrame(marg).to_csv(RESULTS / f"marginal_{tag}.csv.gz", index=False)
    print(f"{len(tasks)} datasets in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
