"""Build the tables and figures used in research/BINNING.md from research/results.

Usage::

    python -m research.report [--preset full]

Writes ``research/fig_*.png`` and ``research/results/tables_<preset>.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"

# Fixed categorical order; the same estimator keeps the same colour everywhere.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

LEGACY = "fd/shuffle (current)"
PROPOSED = "hybrid[half_cbrt]/auto (proposed)"
MAIN = [
    (LEGACY, "FD + 1 shuffle (current)"),
    ("scott+ints/shuffle", "Scott width"),
    (PROPOSED, "Hybrid rank bins, k=ceil(n^(1/3)/2), auto correction (proposed)"),
    ("hybrid[cbrt]+ints/miller_madow", "Hybrid rank bins, k=ceil(n^(1/3)), Miller-Madow"),
    ("sklearn_ksg", "sklearn KSG"),
    ("sklearn_ksg_ranks", "sklearn KSG on ranks"),
]


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def md_table(df: pd.DataFrame, fmt="{:.3f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([str(df.index.name or "")] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if isinstance(v, float) else str(v)) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def fig_ranking(rank: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True)
    for ax, metric, title in zip(axes, ["spearman", "precision_at_k"], ["Spearman with true MI", "Precision@k of informative features"]):
        for (key, label), color in zip(MAIN, COLORS):
            sub = rank[rank.estimator == key].groupby("n")[metric].mean()
            if sub.empty:
                continue
            ax.plot(sub.index, sub.values, color=color, linewidth=2, marker="o", markersize=5, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("rows (n)")
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_marginals(absd: pd.DataFrame, out: Path):
    sub = absd[(absd.rho == 0.6) & (absd.n == 5000) & (absd.target == "continuous")]
    keys = [(LEGACY, "FD + 1 shuffle (current)"), ("hybrid[cbrt]+ints/miller_madow", "Hybrid k=ceil(n^(1/3)), Miller-Madow"),
            (PROPOSED, "Hybrid k=ceil(n^(1/3)/2), auto correction (proposed)"), ("sklearn_ksg", "sklearn KSG")]
    ratio = {}
    for key, _ in keys:
        g = sub[sub.estimator == key].groupby("marginal")
        ratio[key] = g.estimate.mean() / g.truth.mean()
    order = ratio[LEGACY].sort_values().index
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(order))
    for i, ((key, label), color) in enumerate(zip(keys, [COLORS[0], COLORS[3], COLORS[2], COLORS[4]])):
        ax.scatter(ratio[key].loc[order].values, y + (i - 1.5) * 0.16, color=color, s=28, label=label, zorder=3)
    ax.axvline(1.0, color=MUTED, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=9)
    ax.set_xlabel("mean estimate / true MI   (rho = 0.6, n = 5000, continuous target)")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_kbias(loss: pd.DataFrame, null: pd.DataFrame, ksweep: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    for (rho, g), color in zip(loss.groupby("rho"), COLORS):
        ax.plot(g.k, g.ratio, color=color, linewidth=2, marker="o", markersize=4, label=f"rho = {rho}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("equal-frequency bins per axis (k)")
    ax.set_title("Discretisation loss, n = infinity\n(binned MI / true MI)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    ax = axes[1]
    sub = null[null.n == 1000]
    for (corr, g), color in zip(sub.groupby("correction", sort=False), COLORS):
        df = (g.kx - 1) * (g.ky - 1)
        ax.plot(df, g["sd"], color=color, linewidth=2, marker="o", markersize=4, label=corr)
    df = np.sort(((sub.kx - 1) * (sub.ky - 1)).unique())
    ax.plot(df, np.sqrt(2 * df) / (2 * 1000), color=MUTED, linestyle="--", linewidth=1, label="sqrt(2 df) / 2n")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("degrees of freedom (kx-1)(ky-1)")
    ax.set_title("Noise of independent pairs, n = 1000\n(sd of corrected estimate)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    ax = axes[2]
    ks = ksweep[ksweep.estimator.str.contains(r"cbrt\]\+ints/miller_madow")].copy()
    ks["c"] = ks.estimator.str.extract(r"\[([0-9.]+)cbrt")[0].astype(float)
    for (n, g), color in zip(ks.groupby("n"), COLORS):
        s = g.groupby("c").spearman.mean()
        ax.plot(s.index, s.values, color=color, linewidth=2, marker="o", markersize=4, label=f"n = {n}")
    ax.set_xlabel("c in k = ceil(c n^(1/3))   (Miller-Madow)")
    ax.set_title("Ranking quality vs bin count\n(Spearman with true MI)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_abs(absd: pd.DataFrame, out: Path):
    absd = absd.assign(err=absd.estimate - absd.truth)
    keys = [(LEGACY, "FD + 1 shuffle (current)"), (PROPOSED, "Hybrid k=ceil(n^(1/3)/2), auto correction (proposed)"),
            ("hybrid[cbrt]+ints/miller_madow", "Hybrid k=ceil(n^(1/3)), Miller-Madow"),
            ("hybrid[2cbrt]+ints/miller_madow", "Hybrid k=ceil(2 n^(1/3)), Miller-Madow"),
            ("sklearn_ksg", "sklearn KSG"), ("sklearn_ksg_ranks", "sklearn KSG on ranks")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, rho in zip(axes, [0.3, 0.9]):
        for (key, label), color in zip(keys, COLORS):
            g = absd[(absd.estimator == key) & (absd.rho == rho)].groupby("n").err.apply(lambda s: np.sqrt(np.mean(s**2)))
            ax.plot(g.index, g.values, color=color, linewidth=2, marker="o", markersize=4, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("rows (n)")
        ax.set_title(f"RMSE vs exact MI, rho = {rho} (all marginals)", fontsize=10, color=INK, loc="left")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full")
    args = ap.parse_args(argv)
    p = args.preset
    rank = pd.read_csv(RESULTS / f"ranking_{p}.csv.gz")
    absd = pd.read_csv(RESULTS / f"absolute_{p}.csv.gz")
    sel = pd.read_csv(RESULTS / f"selection_{p}.csv.gz")
    loss = pd.read_csv(RESULTS / f"kbias_loss_{p}.csv.gz")
    null = pd.read_csv(RESULTS / f"kbias_null_{p}.csv.gz")
    order = pd.read_csv(RESULTS / f"kbias_order_{p}.csv.gz")
    fdb = pd.read_csv(RESULTS / f"fd_bins_{p}.csv.gz")
    chan = pd.read_csv(RESULTS / f"channels_{p}.csv.gz")
    ksweep_path = RESULTS / f"ranking_ksweep_{p}.csv.gz"
    ksweep = pd.read_csv(ksweep_path) if ksweep_path.exists() else None
    speed_path = RESULTS / f"speed_{p}.csv.gz"
    speed = pd.read_csv(speed_path) if speed_path.exists() else None

    fig_ranking(rank, HERE / "fig_ranking.png")
    fig_marginals(absd, HERE / "fig_marginals.png")
    if ksweep is not None:
        fig_kbias(loss, null, ksweep, HERE / "fig_bin_count.png")
    fig_abs(absd, HERE / "fig_absolute.png")

    out = []
    metrics = ["spearman", "kendall", "spearman_informative", "precision_at_k", "top10_overlap", "ndcg10"]
    t = rank.groupby("estimator")[metrics + ["seconds"]].mean().sort_values("spearman", ascending=False)
    t["seconds"] *= 1000
    t = t.rename(columns={"seconds": "ms/dataset"})
    out += ["## Ranking, all scenarios/targets/n (mean over datasets)", md_table(t)]
    for col in ["n", "scenario", "target"]:
        tt = rank.pivot_table(index="estimator", columns=col, values="spearman")
        tt = tt.loc[[k for k, _ in MAIN if k in tt.index] + ["hybrid[half_cbrt]+ints/shuffle", "hybrid[cbrt]+ints/shuffle", "fd+ints/shuffle", "darbellay_vajda"]]
        out += [f"## Spearman by {col}", md_table(tt)]
        tt = rank.pivot_table(index="estimator", columns=col, values="precision_at_k")
        tt = tt.loc[[k for k, _ in MAIN if k in tt.index] + ["hybrid[half_cbrt]+ints/shuffle", "darbellay_vajda"]]
        out += [f"## Precision@k by {col}", md_table(tt)]
    if ksweep is not None:
        tk = ksweep.pivot_table(index="estimator", columns="n", values="spearman")
        tk["all"] = ksweep.groupby("estimator").spearman.mean()
        out += ["## k sweep: Spearman", md_table(tk.sort_values("all", ascending=False))]
        tk = ksweep.pivot_table(index="estimator", columns="n", values="precision_at_k")
        tk["all"] = ksweep.groupby("estimator").precision_at_k.mean()
        out += ["## k sweep: precision@k", md_table(tk.sort_values("all", ascending=False))]

    absd = absd.assign(err=absd.estimate - absd.truth)
    rm = lambda s: float(np.sqrt(np.mean(s**2)))  # noqa: E731
    sub = absd[absd.n <= 20000]
    out += ["## Absolute error: RMSE by n (n <= 20000, all marginals, rho, targets)",
            md_table(sub.pivot_table(index="estimator", columns="n", values="err", aggfunc=rm), "{:.4f}")]
    out += ["## Absolute error: bias by rho", md_table(sub.pivot_table(index="estimator", columns="rho", values="err", aggfunc="mean"), "{:.4f}")]
    out += ["## Absolute error: RMSE by rho", md_table(sub.pivot_table(index="estimator", columns="rho", values="err", aggfunc=rm), "{:.4f}")]
    s6 = absd[(absd.rho == 0.6) & (absd.n == 5000) & (absd.target == "continuous")]
    r = (s6.groupby(["marginal", "estimator"]).estimate.mean() / s6.groupby(["marginal", "estimator"]).truth.mean()).unstack()
    cols = [LEGACY, "scott+ints/shuffle", "knuth+ints/shuffle", PROPOSED, "hybrid[cbrt]+ints/miller_madow", "sklearn_ksg", "sklearn_ksg_ranks"]
    out += ["## Estimate / truth by marginal (rho 0.6, n 5000, continuous target)", md_table(r[cols], "{:.2f}")]
    z = absd[(absd.rho == 0.0) & (absd.target == "continuous")]
    out += ["## Independent pairs: false signal (mean estimate, rho = 0)",
            md_table(z.pivot_table(index="estimator", columns="n", values="estimate"), "{:.4f}")]

    st = sel.pivot_table(index="config", columns="ranker", values="weighted_coverage")
    out += ["## Selection: weighted source coverage of the first 10 picks", md_table(st)]
    st = sel.pivot_table(index=["config"], columns=["ranker", "n"], values="weighted_coverage")
    st.columns = [f"{a} n={b}" for a, b in st.columns]
    out += ["## Selection by n", md_table(st)]
    st = sel.pivot_table(index="config", columns="ranker", values="seconds")
    out += ["## Selection: seconds per run", md_table(st)]

    nl = null.copy()
    out += ["## Null calibration (independent, equal-frequency bins)", md_table(nl.set_index("n"), "{:.4f}")]
    out += ["## Same true MI, k=4 vs k=32: P(k=32 feature scores higher)", md_table(order.pivot_table(index="correction", columns="n", values="p_more_bins_wins"))]
    out += ["## Discretisation loss (exact)", md_table(loss.pivot_table(index="k", columns="rho", values="ratio"))]
    out += ["## FD labels per marginal", md_table(fdb.pivot_table(index="marginal", columns="n", values="fd_labels"), "{:.0f}")]
    chan = chan.assign(err=chan.estimate - chan.truth)
    out += ["## k-ary symmetric channels: bias", md_table(chan.pivot_table(index="estimator", columns=["k", "n"], values="err", aggfunc="mean"), "{:.4f}")]
    if speed is not None:
        sp = speed[speed.kind == "discretize"].pivot_table(index="name", columns=["n", "shape"], values="seconds") * 1000
        sp.columns = [f"n={a} {b}" for a, b in sp.columns]
        out += ["## discretize() time (ms, best of 5)", md_table(sp, "{:.2f}")]
        sp = speed[speed.kind == "scores"].pivot_table(index="name", columns=["n", "shape"], values="seconds")
        sp.columns = [f"n={a} {b}" for a, b in sp.columns]
        out += ["## select_features_by_mutual_information, p = 50 (s, single process)", md_table(sp, "{:.3f}")]
    (RESULTS / f"tables_{p}.md").write_text("\n\n".join(out) + "\n")
    print("wrote", RESULTS / f"tables_{p}.md")


if __name__ == "__main__":
    main()
