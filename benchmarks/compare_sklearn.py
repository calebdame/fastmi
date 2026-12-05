"""Compare pymutualinfo with scikit-learn's mutual information estimators.

Three sections, all with fixed seeds:

* ``speed``: wall-clock time of ``select_features_by_mutual_information`` against
  ``sklearn.feature_selection.mutual_info_classif`` / ``mutual_info_regression``
  over a grid of sample sizes, feature counts, data distributions, target types and
  ``n_jobs`` settings.
* ``accuracy``: bias / standard deviation / RMSE of single MI estimates against
  analytic ground truth (bivariate Gaussians, discrete symmetric channels and a
  continuous-feature / binary-target channel).
* ``selection``: recovery of known informative features on synthetic datasets for
  pymutualinfo MI ranking, mRMR, CMIM and JMI versus the sklearn MI ranking, plus the
  Spearman rank agreement between the pymutualinfo and sklearn scores.

scikit-learn uses the Kraskov (KSG) k-nearest-neighbour estimator with
``n_neighbors=3`` for continuous features and adds a little noise to continuous
columns, so ``random_state`` is fixed. Columns that are genuinely discrete are
passed with ``discrete_features`` set accordingly (its best mode for such data).
sklearn cannot take NaN or string columns: NaN cases run for pymutualinfo only, and
mixed data is ordinal-encoded for sklearn outside the timed region.

sklearn runs that would exceed ``--sk-cap`` seconds are not executed. Their time
is projected from a probe on two columns and reported as ``>cap (~Xs)``.

Usage::

    python benchmarks/compare_sklearn.py --preset medium --markdown out.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.datasets import make_classification
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pymutualinfo import (  # noqa: E402
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)

warnings.filterwarnings("ignore")

PRESETS = {
    "small": dict(
        core_n=[1_000, 10_000], core_p=[10, 100], wide_n=[10_000], variant_n=[10_000],
        jobs=[1, 8], acc_n=[100, 1_000], acc_reps=10, sel_n=[2_000], sel_seeds=2,
    ),
    "medium": dict(
        core_n=[1_000, 10_000, 100_000, 1_000_000], core_p=[10, 100], wide_n=[10_000],
        variant_n=[10_000, 100_000], jobs=[1, 8], acc_n=[100, 1_000, 10_000],
        acc_reps=20, sel_n=[2_000, 20_000], sel_seeds=3,
    ),
    "large": dict(
        core_n=[1_000, 10_000, 100_000, 1_000_000], core_p=[10, 100, 1_000],
        wide_n=[10_000, 100_000], variant_n=[10_000, 100_000, 1_000_000], jobs=[1, 8],
        acc_n=[100, 1_000, 10_000, 100_000], acc_reps=30, sel_n=[2_000, 20_000, 100_000],
        sel_seeds=5,
    ),
}


# --------------------------------------------------------------------------- utils


def _best_time(fn, repeats: int = 2, budget: float = 5.0) -> float:
    """Best-of wall time; stops repeating once a single run exceeds *budget*."""
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        if elapsed > budget:
            break
    return best


def _sk_mi(X, y, target_kind, discrete, n_jobs=1, seed=0):
    func = mutual_info_regression if target_kind == "continuous" else mutual_info_classif
    return func(
        X, y, discrete_features=discrete, n_neighbors=3, random_state=seed, n_jobs=n_jobs
    )


def _fast_target_type(target_kind: str) -> str:
    return {"binary": "binary", "multiclass": "classification", "continuous": "continuous"}[
        target_kind
    ]


def _fmt_t(value) -> str:
    if isinstance(value, str):
        return value
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.3f}" if value < 10 else f"{value:.1f}"


def _md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


# ------------------------------------------------------------------------ data


def make_data(kind: str, n: int, p: int, target_kind: str, seed: int):
    """Return (X_fast, X_sklearn, y, sklearn_discrete) for a speed-grid case."""
    rng = np.random.default_rng(seed)
    discrete = False
    if kind in {"gaussian", "float32", "nan"}:
        X = rng.normal(size=(n, p))
    elif kind == "t3":
        X = rng.standard_t(3, size=(n, p))
    elif kind == "lognormal":
        X = rng.lognormal(0.0, 1.0, size=(n, p))
    elif kind == "lowcard":
        X = rng.integers(0, 5, size=(n, p)).astype(float)
        discrete = True
    elif kind == "ids":
        X = rng.integers(0, max(n // 2, 2), size=(n, p)).astype(float)
        discrete = True
    elif kind == "mixed":
        X = rng.normal(size=(n, p))
    else:
        raise ValueError(kind)

    signal = X[:, 0] + 0.5 * X[:, 1 % p]
    if kind in {"lognormal"}:
        signal = np.log(X[:, 0]) + 0.5 * np.log(X[:, 1 % p])
    if kind in {"lowcard", "ids"}:
        signal = (X[:, 0] % 5) - 2 + 0.5 * ((X[:, 1 % p] % 5) - 2)
    noise = rng.normal(scale=0.5, size=n)
    if target_kind == "binary":
        y = (signal + noise > np.median(signal)).astype(int)
    elif target_kind == "multiclass":
        y = np.digitize(signal + noise, np.quantile(signal + noise, [0.2, 0.4, 0.6, 0.8]))
    else:
        y = signal + noise

    X_fast, X_sk, sk_discrete = X, X, discrete
    if kind == "float32":
        X_fast = X_sk = X.astype(np.float32)
    elif kind == "nan":
        X_fast = X.copy()
        X_fast[rng.random(X.shape) < 0.1] = np.nan
        X_sk = None
    elif kind == "mixed":
        n_cat = p // 2
        cats = np.array(list("abcdefgh"), dtype=object)
        cat_codes = rng.integers(0, 8, size=(n, n_cat))
        X_fast = pd.DataFrame(X[:, : p - n_cat], columns=[f"num{i}" for i in range(p - n_cat)])
        for j in range(n_cat):
            X_fast[f"cat{j}"] = cats[cat_codes[:, j]]
        X_sk = np.column_stack([X[:, : p - n_cat], cat_codes]).astype(float)
        sk_discrete = np.r_[np.zeros(p - n_cat, bool), np.ones(n_cat, bool)]
    return X_fast, X_sk, y, sk_discrete


# ----------------------------------------------------------------------- speed


@dataclass
class SpeedRow:
    kind: str
    target: str
    n: int
    p: int
    n_jobs: int
    fast: float | None
    sk: float | str | None
    extra: dict = field(default_factory=dict)


def _time_sklearn(X, y, target_kind, discrete, n_jobs, cap):
    """Run sklearn unless a two-column probe projects past *cap* seconds."""
    p = X.shape[1]
    probe_cols = min(2, p)
    probe_disc = discrete if np.isscalar(discrete) else discrete[:probe_cols]
    start = time.perf_counter()
    _sk_mi(X[:, :probe_cols], y, target_kind, probe_disc, n_jobs=1)
    probe = time.perf_counter() - start
    projected = probe / probe_cols * p / (min(n_jobs, p) if n_jobs > 1 else 1)
    if projected > cap:
        return f">{cap:.0f}s (~{projected:.0f}s)"
    if probe_cols == p and n_jobs == 1:
        return probe
    return _best_time(lambda: _sk_mi(X, y, target_kind, discrete, n_jobs=n_jobs), budget=2.0)


def run_speed(cfg, cap, log):
    rows: list[SpeedRow] = []

    def case(kind, target_kind, n, p, n_jobs, sklearn=True):
        X_fast, X_sk, y, disc = make_data(kind, n, p, target_kind, seed=n + p)
        kw = dict(target_type=_fast_target_type(target_kind), n_jobs=n_jobs)
        if kind == "mixed":
            kw["encoding"] = "label"
        fast = _best_time(lambda: select_features_by_mutual_information(X_fast, y, **kw))
        sk = None
        if sklearn and X_sk is not None:
            sk = _time_sklearn(X_sk, y, target_kind, disc, n_jobs, cap)
        row = SpeedRow(kind, target_kind, n, p, n_jobs, fast, sk)
        rows.append(row)
        log(f"speed {kind:9s} {target_kind:10s} n={n:>8d} p={p:>5d} jobs={n_jobs} "
            f"fast={_fmt_t(fast)} sk={_fmt_t(sk)}")

    for n in cfg["core_n"]:
        for p in cfg["core_p"]:
            for jobs in cfg["jobs"]:
                case("gaussian", "binary", n, p, jobs)
    for n in cfg["wide_n"]:
        case("gaussian", "binary", n, 1_000, max(cfg["jobs"]), sklearn=True)
    for n in cfg["variant_n"]:
        for kind in ["gaussian", "t3", "lognormal", "lowcard", "ids", "float32", "mixed", "nan"]:
            for target_kind in ["binary", "multiclass", "continuous"]:
                case(kind, target_kind, n, 10, 1)
    return rows


# -------------------------------------------------------------------- accuracy


def _gauss_case(rho, n, rng):
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
    return z[:, [0]], z[:, 1], -0.5 * np.log(1 - rho**2)


def _channel_case(k, eps, n, rng):
    """k-ary symmetric channel with uniform input; returns MI in nats."""
    x = rng.integers(0, k, n)
    flip = rng.random(n) < eps
    other = (x + rng.integers(1, k, n)) % k
    y = np.where(flip, other, x)
    true = np.log(k) + (1 - eps) * np.log(1 - eps) + eps * np.log(eps / (k - 1))
    return x, y, true


def _threshold_case(eps, n, rng):
    """Continuous x, y = 1[x > 0] flipped with prob eps: MI = log 2 - H(eps)."""
    x = rng.normal(size=n)
    y = ((x > 0) ^ (rng.random(n) < eps)).astype(int)
    true = np.log(2) + eps * np.log(eps) + (1 - eps) * np.log(1 - eps)
    return x.reshape(-1, 1), y, true


def run_accuracy(cfg, log):
    rows = []
    reps = cfg["acc_reps"]

    def summarise(name, setting, n, true, fast, sk, plugin=None):
        fast, sk = np.asarray(fast), np.asarray(sk)
        row = dict(case=name, setting=setting, n=n, true=true,
                   fast_bias=fast.mean() - true, fast_sd=fast.std(),
                   fast_rmse=np.sqrt(np.mean((fast - true) ** 2)),
                   sk_bias=sk.mean() - true, sk_sd=sk.std(),
                   sk_rmse=np.sqrt(np.mean((sk - true) ** 2)))
        if plugin is not None:
            plugin = np.asarray(plugin)
            row["plugin_rmse"] = np.sqrt(np.mean((plugin - true) ** 2))
            row["plugin_bias"] = plugin.mean() - true
        rows.append(row)
        log(f"acc {name:10s} {setting:12s} n={n:>6d} true={true:.3f} "
            f"fast rmse={row['fast_rmse']:.3f} sk rmse={row['sk_rmse']:.3f}")

    for n in cfg["acc_n"]:
        r = reps if n <= 10_000 else max(5, reps // 3)
        for rho in [0.0, 0.3, 0.6, 0.9]:
            fast, sk = [], []
            for rep in range(r):
                rng = np.random.default_rng(1000 * rep + n)
                X, y, true = _gauss_case(rho, n, rng)
                fast.append(select_features_by_mutual_information(X, y, target_type="continuous")[0])
                sk.append(mutual_info_regression(X, y, n_neighbors=3, random_state=rep)[0])
            summarise("gaussian", f"rho={rho}", n, true, fast, sk)
        for k, eps in [(2, 0.1), (2, 0.4), (8, 0.2)]:
            fast, sk, plug = [], [], []
            for rep in range(r):
                rng = np.random.default_rng(2000 * rep + n + k)
                x, y, true = _channel_case(k, eps, n, rng)
                fast.append(select_features_by_mutual_information(
                    x.reshape(-1, 1).astype(float), y, target_type="classification")[0])
                sk.append(mutual_info_classif(x.reshape(-1, 1), y, discrete_features=True,
                                              random_state=rep)[0])
                plug.append(mutual_info_score(x, y))
            summarise("channel", f"k={k},eps={eps}", n, true, fast, sk, plug)
        for eps in [0.05, 0.25]:
            fast, sk = [], []
            for rep in range(r):
                rng = np.random.default_rng(3000 * rep + n)
                X, y, true = _threshold_case(eps, n, rng)
                fast.append(select_features_by_mutual_information(X, y, target_type="binary")[0])
                sk.append(mutual_info_classif(X, y, n_neighbors=3, random_state=rep)[0])
            summarise("threshold", f"eps={eps}", n, true, fast, sk)
    return rows


# ------------------------------------------------------------------- selection


def sel_datasets(n, seed):
    """Yield (name, X, y, target_kind, groups, sk_discrete).

    ``groups`` lists the informative signals; each group holds the feature indices
    that carry that signal (an informative feature plus any redundant copies).
    """
    rng = np.random.default_rng(seed)

    X, y = make_classification(
        n_samples=n, n_features=50, n_informative=5, n_redundant=5, n_repeated=0,
        n_clusters_per_class=2, shuffle=False, random_state=seed,
    )
    # Redundant columns are linear combinations of the informative ones; any of the
    # ten counts as relevant.
    yield "linear-classif", X, y, "binary", [[i] for i in range(10)], False

    X = rng.normal(size=(n, 30))
    X[:, 5] = X[:, 0] + 0.1 * rng.normal(size=n)  # redundant copy of x0
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + np.abs(X[:, 2]) + X[:, 3] * X[:, 4]
    y = y + 0.3 * rng.normal(size=n)
    yield "nonlinear-reg", X, y, "continuous", [[0, 5], [1], [2], [3], [4]], False

    X = np.column_stack([
        rng.lognormal(0, 1, n), rng.standard_t(3, n), rng.lognormal(0, 1.5, n),
        rng.standard_t(2, n), rng.normal(size=(n, 26)),
    ])
    X[:, 4] = np.log(X[:, 0]) + 0.05 * rng.normal(size=n)  # monotone copy of x0
    score = np.log(X[:, 0]) + np.tanh(X[:, 1]) + 0.5 * np.log(X[:, 2]) + np.sign(X[:, 3])
    y = (score + 0.5 * rng.normal(size=n) > np.median(score)).astype(int)
    yield "skewed-classif", X, y, "binary", [[0, 4], [1], [2], [3]], False

    X = rng.integers(0, 10, size=(n, 30)).astype(float)
    X[:, 3] = X[:, 2]  # exact duplicate
    y = (((X[:, 0] > 4) ^ (X[:, 1] > 4)) | (X[:, 2] > 7)).astype(int)
    yield "discrete-xor", X, y, "binary", [[0], [1], [2, 3]], True

    X = rng.normal(size=(n, 40))
    X[:, 6] = X[:, 0] + 0.05 * rng.normal(size=n)
    X[:, 7] = X[:, 1] + 0.05 * rng.normal(size=n)
    score = X[:, 0] + X[:, 1] + X[:, 2] + X[:, 3]
    y = np.digitize(score + rng.normal(size=n), [-2, -0.5, 0.5, 2])
    yield "redundant-multiclass", X, y, "multiclass", [[0, 6], [1, 7], [2], [3]], False


def _group_recall(ranking, groups) -> float:
    k = len(groups)
    top = set(np.asarray(ranking)[:k].tolist())
    return sum(bool(top & set(g)) for g in groups) / k


def _relevant_precision(ranking, groups) -> float:
    k = len(groups)
    relevant = {i for g in groups for i in g}
    return sum(i in relevant for i in np.asarray(ranking)[:k]) / k


def run_selection(cfg, log):
    rows, rank_rows = [], []
    for n in cfg["sel_n"]:
        for seed in range(cfg["sel_seeds"]):
            for name, X, y, target_kind, groups, disc in sel_datasets(n, seed):
                tt = _fast_target_type(target_kind)
                methods = {}
                t0 = time.perf_counter()
                fast_scores = select_features_by_mutual_information(X, y, target_type=tt)
                methods["pymutualinfo MI"] = (np.argsort(-fast_scores, kind="stable"),
                                         time.perf_counter() - t0)
                for label, fn in [("pymutualinfo mRMR", select_features_by_mrmr),
                                  ("pymutualinfo CMIM", select_features_by_cmim),
                                  ("pymutualinfo JMI", select_features_by_jmi)]:
                    t0 = time.perf_counter()
                    ranking = fn(X, y, target_type=tt)
                    methods[label] = (ranking, time.perf_counter() - t0)
                t0 = time.perf_counter()
                sk_scores = _sk_mi(X, y, target_kind, disc, seed=seed)
                methods["sklearn MI"] = (np.argsort(-sk_scores, kind="stable"),
                                         time.perf_counter() - t0)
                for label, (ranking, secs) in methods.items():
                    rows.append(dict(dataset=name, n=n, seed=seed, method=label,
                                     group_recall=_group_recall(ranking, groups),
                                     precision=_relevant_precision(ranking, groups),
                                     seconds=secs))
                rho = spearmanr(fast_scores, sk_scores).statistic
                relevant = sorted({i for g in groups for i in g})
                rho_rel = spearmanr(fast_scores[relevant], sk_scores[relevant]).statistic
                k = len(groups)
                overlap = len(set(np.argsort(-fast_scores)[:k]) & set(np.argsort(-sk_scores)[:k])) / k
                rank_rows.append(dict(dataset=name, n=n, seed=seed, spearman=rho,
                                      spearman_relevant=rho_rel, topk_overlap=overlap))
                log(f"sel {name:22s} n={n:>6d} seed={seed} " + " ".join(
                    f"{m.split()[-1]}={_group_recall(r, groups):.2f}"
                    for m, (r, _) in methods.items()) + f" spearman={rho:.2f}")
    return rows, rank_rows


# --------------------------------------------------------------------- reports


def markdown_report(speed, acc, sel, ranks, cap) -> str:
    parts = []
    if speed:
        parts.append("### Speed: Gaussian features, binary target\n")
        seen, core = set(), []
        for r in speed:
            key = (r.n, r.p, r.n_jobs)
            if r.kind == "gaussian" and r.target == "binary" and key not in seen:
                seen.add(key)
                core.append(r)
        rows = []
        for r in core:
            ratio = (f"{r.sk / r.fast:.0f}x" if isinstance(r.sk, float) and r.fast else "")
            rows.append([f"{r.n:,}", r.p, r.n_jobs, _fmt_t(r.fast), _fmt_t(r.sk), ratio])
        parts.append(_md_table(["n", "p", "n_jobs", "pymutualinfo (s)", "sklearn (s)",
                                "speed-up"], rows))
        parts.append(f"\n`>cap` = sklearn projected beyond the {cap:.0f}s cap from a 2-column "
                     "probe and not run.\n")
        parts.append("### Speed: data and target variants (p=10, n_jobs=1)\n")
        seen, rows = set(), []
        variant_n = sorted({r.n for r in speed if r.kind != "gaussian"})
        for r in sorted(speed, key=lambda r: r.n):
            key = (r.kind, r.target, r.n)
            if r.p != 10 or r.n_jobs != 1 or r.n not in variant_n or key in seen:
                continue
            seen.add(key)
            ratio = (f"{r.sk / r.fast:.0f}x" if isinstance(r.sk, float) and r.fast else "")
            sk = "unsupported (NaN)" if r.kind == "nan" else _fmt_t(r.sk)
            rows.append([r.kind, r.target, f"{r.n:,}", _fmt_t(r.fast), sk, ratio])
        parts.append(_md_table(["data", "target", "n", "pymutualinfo (s)", "sklearn (s)",
                                "speed-up"], rows))
    if acc:
        parts.append("\n### Accuracy against analytic MI (nats)\n")
        rows = []
        for a in acc:
            rows.append([a["case"], a["setting"], f"{a['n']:,}", f"{a['true']:.3f}",
                         f"{a['fast_bias']:+.3f}", f"{a['fast_sd']:.3f}",
                         f"{a['fast_rmse']:.3f}", f"{a['sk_bias']:+.3f}", f"{a['sk_sd']:.3f}",
                         f"{a['sk_rmse']:.3f}",
                         f"{a['plugin_rmse']:.3f}" if "plugin_rmse" in a else ""])
        parts.append(_md_table(["case", "setting", "n", "true MI", "fast bias", "fast sd",
                                "fast RMSE", "sk bias", "sk sd", "sk RMSE",
                                "plug-in RMSE"], rows))
    if sel:
        parts.append("\n### Feature selection: informative-signal recall@k (mean over seeds)\n")
        df = pd.DataFrame(sel)
        piv = df.pivot_table(index=["dataset", "n"], columns="method", values="group_recall")
        order = ["pymutualinfo MI", "pymutualinfo mRMR", "pymutualinfo CMIM", "pymutualinfo JMI", "sklearn MI"]
        rows = [[d, f"{n:,}"] + [f"{piv.loc[(d, n), m]:.2f}" for m in order]
                for d, n in piv.index]
        parts.append(_md_table(["dataset", "n"] + order, rows))
        parts.append("\n### Feature selection: mean time per ranking (s)\n")
        piv = df.pivot_table(index=["dataset", "n"], columns="method", values="seconds")
        rows = [[d, f"{n:,}"] + [_fmt_t(piv.loc[(d, n), m]) for m in order]
                for d, n in piv.index]
        parts.append(_md_table(["dataset", "n"] + order, rows))
        rk = pd.DataFrame(ranks).groupby(["dataset", "n"])[
            ["spearman", "spearman_relevant", "topk_overlap"]].mean()
        parts.append("\n### Rank agreement between pymutualinfo MI and sklearn MI scores\n")
        parts.append(_md_table(
            ["dataset", "n", "Spearman (all features)", "Spearman (relevant features)",
             "top-k overlap"],
            [[d, f"{n:,}", f"{r.spearman:.2f}", f"{r.spearman_relevant:.2f}",
              f"{r.topk_overlap:.2f}"] for (d, n), r in rk.iterrows()]))
    return "\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--preset", choices=PRESETS, default="medium")
    parser.add_argument("--sections", default="speed,accuracy,selection")
    parser.add_argument("--sk-cap", type=float, default=60.0,
                        help="skip sklearn runs projected to exceed this many seconds")
    parser.add_argument("--json", help="write raw results to this JSON file")
    parser.add_argument("--markdown", help="write markdown tables to this file")
    parser.add_argument("--from-json", help="re-render tables from a previous --json file")
    args = parser.parse_args(argv)
    if args.from_json:
        with open(args.from_json) as fh:
            raw = json.load(fh)
        speed = [SpeedRow(**r) for r in raw["speed"]]
        print(markdown_report(speed, raw["accuracy"], raw["selection"], raw["ranks"],
                              args.sk_cap))
        return
    cfg = PRESETS[args.preset]
    sections = set(args.sections.split(","))

    def log(msg):
        print(msg, flush=True)

    started = time.perf_counter()
    speed = run_speed(cfg, args.sk_cap, log) if "speed" in sections else []
    acc = run_accuracy(cfg, log) if "accuracy" in sections else []
    sel, ranks = run_selection(cfg, log) if "selection" in sections else ([], [])
    report = markdown_report(speed, acc, sel, ranks, args.sk_cap)
    log(f"total {time.perf_counter() - started:.0f}s")
    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write(report)
    else:
        print(report)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dict(speed=[r.__dict__ for r in speed], accuracy=acc,
                           selection=sel, ranks=ranks), fh, indent=1, default=float)


if __name__ == "__main__":
    main()
