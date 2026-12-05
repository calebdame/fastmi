"""How the bin count k drives bias, noise and ranking errors.

1. Null calibration: independent X, Y binned into kx x ky equal-frequency bins.
   Mean and spread of each bias-corrected estimate versus the first-order
   plug-in bias (kx - 1)(ky - 1) / (2n).
2. Pairwise ordering: two features with the same true MI but different bin
   counts; how often does the one with more bins score higher?
3. Asymptotic discretisation loss of equal-frequency binning for a bivariate
   Gaussian (exact, no sampling).
4. Freedman-Diaconis bin counts by marginal shape and n.

Usage::

    python -m research.run_kbias --preset ci|full
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pymutualinfo.binning import equal_frequency_codes
from pymutualinfo.mutual_information import _mi_discrete
from pymutualinfo.utils import discretize

from .datasets import MARGINALS
from .truth import gaussian_mi

RESULTS = Path(__file__).parent / "results"
CORRECTIONS = ["none", "shuffle", "shuffle_mean", "miller_madow", "grassberger"]


def null_calibration(ns, ks, reps):
    rows = []
    rng = np.random.default_rng(0)
    for n in ns:
        for kx, ky in ks:
            vals = {c: [] for c in CORRECTIONS}
            for _ in range(reps):
                x = equal_frequency_codes(rng.standard_normal(n), kx)
                y = equal_frequency_codes(rng.standard_normal(n), ky)
                for c in CORRECTIONS:
                    vals[c].append(_mi_discrete(x, y, correction=c) / n)
            for c in CORRECTIONS:
                v = np.array(vals[c])
                rows.append(dict(n=n, kx=kx, ky=ky, correction=c, mean=v.mean(), sd=v.std(ddof=1),
                                 theory_bias=(kx - 1) * (ky - 1) / (2 * n),
                                 theory_sd=np.sqrt(2 * (kx - 1) * (ky - 1)) / (2 * n)))
    return rows


def pairwise_order(ns, reps, rho=0.4, k_lo=4, k_hi=32, target_bins=8):
    """Same truth, different k: P(more-bins feature scores higher). 0.5 is fair."""
    rows = []
    rng = np.random.default_rng(1)
    for n in ns:
        wins = {c: 0 for c in CORRECTIONS}
        for _ in range(reps):
            y = rng.standard_normal(n)
            z1 = rho * y + np.sqrt(1 - rho**2) * rng.standard_normal(n)
            z2 = rho * y + np.sqrt(1 - rho**2) * rng.standard_normal(n)
            yb = equal_frequency_codes(y, target_bins)
            a = equal_frequency_codes(z1, k_lo)
            b = equal_frequency_codes(z2, k_hi)
            for c in CORRECTIONS:
                wins[c] += _mi_discrete(b, yb, correction=c) > _mi_discrete(a, yb, correction=c)
        for c in CORRECTIONS:
            rows.append(dict(n=n, k_lo=k_lo, k_hi=k_hi, correction=c, p_more_bins_wins=wins[c] / reps))
    return rows


def discretisation_loss(ks, rhos):
    """Exact I(Q_k(X); Q_k(Y)) for a bivariate Gaussian, equal-frequency bins."""
    x = np.linspace(-8.5, 8.5, 40001)
    w = stats.norm.pdf(x)
    w /= w.sum()
    rows = []
    for rho in rhos:
        s = np.sqrt(1 - rho**2)
        for k in ks:
            cuts = stats.norm.ppf(np.arange(1, k) / k)
            xb = np.searchsorted(cuts, x)
            edges = np.concatenate([[-np.inf], cuts, [np.inf]])
            cdf = stats.norm.cdf((edges[None, :] - rho * x[:, None]) / s)
            py_given_x = np.diff(cdf, axis=1)
            joint = np.zeros((k, k))
            np.add.at(joint, xb, w[:, None] * py_given_x)
            px, py = joint.sum(1), joint.sum(0)
            nz = joint > 0
            mi = float(np.sum(joint[nz] * np.log(joint[nz] / np.outer(px, py)[nz])))
            rows.append(dict(rho=rho, k=k, mi_binned=mi, mi_true=gaussian_mi(rho), ratio=mi / gaussian_mi(rho)))
    return rows


def fd_bin_counts(ns):
    rows = []
    rng = np.random.default_rng(2)
    for n in ns:
        z = rng.standard_normal(n)
        for name, m in MARGINALS.items():
            x = m.apply(z, rng)
            d = discretize(x)
            raw = d is x or (d.dtype == x.dtype and np.array_equal(d, x))
            rows.append(dict(n=n, marginal=name, n_unique=len(np.unique(x)), fd_labels=len(np.unique(d)),
                             fd_kept_raw=bool(raw), hybrid_labels=len(np.unique(discretize(x, "hybrid")))))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=["ci", "full"])
    args = ap.parse_args(argv)
    full = args.preset == "full"
    RESULTS.mkdir(exist_ok=True)
    ks = [(2, 2), (2, 8), (8, 8), (16, 16), (32, 32), (64, 8)]
    pd.DataFrame(null_calibration([500, 5000] if not full else [200, 1000, 5000, 20000], ks, 30 if not full else 300)).to_csv(
        RESULTS / f"kbias_null_{args.preset}.csv.gz", index=False)
    pd.DataFrame(pairwise_order([500, 2000] if not full else [300, 1000, 3000, 10000, 30000], 50 if not full else 400)).to_csv(
        RESULTS / f"kbias_order_{args.preset}.csv.gz", index=False)
    pd.DataFrame(discretisation_loss([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64], [0.3, 0.6, 0.9])).to_csv(
        RESULTS / f"kbias_loss_{args.preset}.csv.gz", index=False)
    pd.DataFrame(fd_bin_counts([300, 3000, 30000, 300000] if full else [1000, 10000])).to_csv(
        RESULTS / f"fd_bins_{args.preset}.csv.gz", index=False)


if __name__ == "__main__":
    main()
