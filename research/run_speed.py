"""Timing of the binning rules and of end-to-end scoring (single process).

Usage::

    python -m research.run_speed --preset ci|full
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pymutualinfo import select_features_by_mutual_information
from pymutualinfo.utils import discretize

RESULTS = Path(__file__).parent / "results"

METHODS = [
    ("fd", None), ("scott", None), ("doane", None), ("mad", None), ("qn", None),
    ("knuth", None), ("shimazaki", None), ("uniform", "cbrt"), ("quantile", "cbrt"),
    ("hybrid", "cbrt"),
    ("hybrid", "half_cbrt"),
]

CONFIGS = {
    "fd/shuffle (current)": dict(binning="fd", bias_correction="shuffle"),
    "hybrid[cbrt]/shuffle": dict(binning="hybrid", n_bins="cbrt", bias_correction="shuffle"),
    "hybrid[cbrt]/miller_madow": dict(binning="hybrid", n_bins="cbrt", bias_correction="miller_madow"),
    "hybrid[cbrt]/shuffle_mean": dict(binning="hybrid", n_bins="cbrt", bias_correction="shuffle_mean"),
    "hybrid[half_cbrt]/miller_madow": dict(binning="hybrid", n_bins="half_cbrt", bias_correction="miller_madow"),
    "hybrid[half_cbrt]/auto (proposed)": dict(binning="hybrid", n_bins="half_cbrt", bias_correction="auto"),
}


def best_of(fn, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def scaling(preset: str) -> pd.DataFrame:
    """Import cost, process start-up and n_jobs scaling (both backends)."""
    import subprocess
    import sys

    from pymutualinfo import pairwise_mutual_information, select_features_by_mrmr

    full = preset == "full"
    rows = []
    code = "import time; t = time.perf_counter(); import pymutualinfo; print(time.perf_counter() - t)"
    imports = [float(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout)
               for _ in range(5)]
    rows.append(dict(case="import pymutualinfo", n_jobs=1, backend="", seconds=min(imports)))
    rng = np.random.default_rng(0)
    tiny = rng.standard_normal((1000, 16))
    tiny_y = (tiny[:, 0] > 0).astype(int)
    big_n = 1_000_000 if full else 100_000
    X = rng.standard_normal((big_n, 40))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    Xp = X[: big_n // 10, :30]
    yp = y[: big_n // 10]
    for backend in ("multiprocessing", "joblib"):
        for jobs in (1, 2, 4, 8):
            if jobs > 1:
                rows.append(dict(case="scores, n=1e3, p=16 (start-up)", n_jobs=jobs, backend=backend,
                                 seconds=best_of(lambda: select_features_by_mutual_information(
                                     tiny, tiny_y, n_jobs=jobs, backend=backend), 2)))
            rows.append(dict(case=f"scores, n={big_n:.0e}, p=40", n_jobs=jobs, backend=backend,
                             seconds=best_of(lambda: select_features_by_mutual_information(
                                 X, y, n_jobs=jobs, backend=backend), 2)))
            rows.append(dict(case=f"mRMR, n={big_n // 10:.0e}, p=30", n_jobs=jobs, backend=backend,
                             seconds=best_of(lambda: select_features_by_mrmr(
                                 Xp, yp, n_jobs=jobs, backend=backend), 2)))
            rows.append(dict(case=f"pairwise MI, n={big_n // 10:.0e}, p=30", n_jobs=jobs, backend=backend,
                             seconds=best_of(lambda: pairwise_mutual_information(
                                 Xp, n_jobs=jobs, backend=backend), 2)))
            print(rows[-1])
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=["ci", "full"])
    ap.add_argument("--scaling", action="store_true", help="only the import and n_jobs scaling runs")
    ap.add_argument("--out", default=None, help="CSV path for --scaling (default: research/results)")
    args = ap.parse_args(argv)
    if args.scaling:
        out = Path(args.out) if args.out else RESULTS / f"speed_scaling_{args.preset}.csv"
        out.parent.mkdir(exist_ok=True)
        scaling(args.preset).to_csv(out, index=False)
        return
    full = args.preset == "full"
    rng = np.random.default_rng(0)
    rows = []
    for n in ([10_000, 100_000, 1_000_000] if full else [10_000, 100_000]):
        cols = {"gauss": rng.standard_normal(n), "lognormal2": np.exp(2 * rng.standard_normal(n)),
                "zi70": np.where(rng.random(n) < 0.7, 0.0, rng.standard_normal(n))}
        for shape, x in cols.items():
            for method, k in METHODS:
                kw = {"method": method} | ({"n_bins": k} if k else {})
                t = best_of(lambda: discretize(x, **kw), 5 if n < 1e6 else 3)
                rows.append(dict(kind="discretize", n=n, p=1, shape=shape, name=f"{method}" + (f"[{k}]" if k else ""), seconds=t))
                print(rows[-1])
    p = 50
    for n in ([20_000, 100_000] if full else [20_000]):
        X = rng.standard_normal((n, p))
        X[:, ::3] = np.exp(2 * X[:, ::3])
        y_cont = X[:, 0] * 0.1 + np.sin(X[:, 1]) + rng.standard_normal(n)
        y_bin = (y_cont > 0.5).astype(int)
        for target, y, tt in [("binary", y_bin, "binary"), ("continuous", y_cont, "continuous")]:
            for name, kw in CONFIGS.items():
                t = best_of(lambda: select_features_by_mutual_information(X, y, target_type=tt, **kw), 3)
                rows.append(dict(kind="scores", n=n, p=p, shape=target, name=name, seconds=t))
                print(rows[-1])
            if n <= 20_000:
                from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

                fn = mutual_info_classif if tt == "binary" else mutual_info_regression
                t = best_of(lambda: fn(X, y, random_state=0), 1)
                rows.append(dict(kind="scores", n=n, p=p, shape=target, name="sklearn_ksg", seconds=t))
                print(rows[-1])
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"speed_{args.preset}.csv.gz", index=False)


if __name__ == "__main__":
    main()
