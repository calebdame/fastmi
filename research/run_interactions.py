"""Interaction (XOR) screening with pairwise_interaction_information.

For datasets where some signal is a pure pairwise interaction, compares the
recall@k of plain MI ranking with the interaction-aware relevance
``max(I(X_i; Y), max_j S[i, j])``, and times the screen against p.

Usage::

    python -m research.run_interactions --preset ci|full
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pymutualinfo import pairwise_interaction_information, select_features_by_mutual_information

RESULTS = Path(__file__).parent / "results"


def datasets(n, p, seed):
    rng = np.random.default_rng(seed)
    # Continuous XOR plus two main effects.
    X = rng.standard_normal((n, p))
    logit = 2.5 * np.sign(X[:, 0] * X[:, 1]) + 0.8 * X[:, 2] + 0.5 * X[:, 3]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    yield "xor+main (continuous)", X, y, [[0], [1], [2], [3]]
    # Discrete XOR from benchmarks/compare_sklearn.py.
    X = rng.integers(0, 10, size=(n, p)).astype(float)
    X[:, 3] = X[:, 2]
    y = (((X[:, 0] > 4) ^ (X[:, 1] > 4)) | (X[:, 2] > 7)).astype(int)
    yield "discrete-xor", X, y, [[0], [1], [2, 3]]
    # Three-level interaction with a continuous target.
    X = rng.standard_normal((n, p))
    yv = np.abs(X[:, 0] + X[:, 1]) - np.abs(X[:, 0] - X[:, 1]) + 0.5 * X[:, 2] + 0.5 * rng.standard_normal(n)
    yield "product (regression)", X, yv, [[0], [1], [2]]


def recall(scores, groups):
    top = set(np.argsort(-scores, kind="stable")[: len(groups)].tolist())
    return sum(bool(top & set(g)) for g in groups) / len(groups)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=["ci", "full"])
    args = ap.parse_args(argv)
    full = args.preset == "full"
    rows = []
    for n in [2000, 20000] if full else [2000]:
        for seed in range(10 if full else 2):
            for name, X, y, groups in datasets(n, 30, seed):
                tt = "continuous" if name.endswith("(regression)") else "binary"
                t0 = time.perf_counter()
                rel = select_features_by_mutual_information(X, y, target_type=tt)
                t_mi = time.perf_counter() - t0
                t0 = time.perf_counter()
                S = pairwise_interaction_information(X, y, target_type=tt)
                t_s = time.perf_counter() - t0
                aware = np.maximum(rel, S.max(axis=1))
                rows.append(dict(dataset=name, n=n, seed=seed, recall_mi=recall(rel, groups),
                                 recall_aware=recall(aware, groups), seconds_mi=t_mi, seconds_screen=t_s))
    timing = []
    rng = np.random.default_rng(0)
    for p in [10, 30, 100] if full else [10, 30]:
        for n in [2000, 20000]:
            X = rng.standard_normal((n, p))
            y = (X[:, 0] * X[:, 1] > 0).astype(int)
            t0 = time.perf_counter()
            pairwise_interaction_information(X, y)
            timing.append(dict(p=p, n=n, seconds=time.perf_counter() - t0))
    RESULTS.mkdir(exist_ok=True)
    summary = pd.DataFrame(rows).groupby(["dataset", "n"])[
        ["recall_mi", "recall_aware", "seconds_mi", "seconds_screen"]
    ].mean()
    summary.reset_index().to_csv(RESULTS / f"interactions_{args.preset}.csv", index=False)
    pd.DataFrame(timing).to_csv(RESULTS / f"interactions_timing_{args.preset}.csv", index=False)
    print(pd.DataFrame(rows).groupby(["dataset", "n"])[["recall_mi", "recall_aware", "seconds_mi", "seconds_screen"]].mean().round(3))
    print(pd.DataFrame(timing))


if __name__ == "__main__":
    main()
