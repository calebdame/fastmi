# pymutualinfo vs scikit-learn

This document compares `pymutualinfo` with scikit-learn's `mutual_info_classif`,
`mutual_info_regression` and `mutual_info_score`. All numbers come from:

```bash
python benchmarks/compare_sklearn.py --preset medium --sk-cap 60 --json results.json --markdown tables.md
```

The script uses fixed seeds and offers `small`, `medium` and `large` presets.
`--from-json` re-renders the tables from a saved JSON file.

**Setup**
- Hardware: AMD Ryzen 7 9800X3D (8 cores, 16 threads), no other heavy load during the
  timed runs.
- Software: Python 3.15, NumPy 2.5.5, scikit-learn 1.9.1, `pymutualinfo` at the
  `audit/2026-12` branch.
- The medium preset takes about 5.5 minutes in total.

**How scikit-learn is configured**
- It uses the KSG k-nearest-neighbour estimator with `n_neighbors=3` and a fixed
  `random_state`.
- Integer and categorical columns are passed with `discrete_features` set, which is
  sklearn's best mode for them. For a discrete feature and discrete target this is
  the plug-in estimator, identical to `mutual_info_score`.
- sklearn cannot take NaN or string columns. NaN cases run for `pymutualinfo` only. Mixed
  data is ordinal-encoded for sklearn outside the timed region. `pymutualinfo` gets the
  raw DataFrame with `encoding="label"`.

**How timings are taken**
- Timings are the best of two runs.
- sklearn runs projected (from a two-column probe) to exceed 60 s are not executed.
  They are reported as `>60s (~projected)`.

## Verdict

### Speed: `pymutualinfo` wins nearly everywhere

On continuous features, per-feature MI scoring is **9-31x faster** than sklearn
with `n_jobs=1`, from n=1e3 to n=1e6. With `n_jobs=8` on both sides it is
**13-20x faster** for n >= 1e5.

| Case | `pymutualinfo` | sklearn |
|---|---|---|
| n=1e6, p=100, serial | 9.5 s | ~220 s (projected) |
| n=1e6, p=100, 8 jobs | 1.9 s | 35 s |
| Continuous target, high-cardinality integer features, n=1e5 | 0.06 s | ~106 s (projected) |

For a continuous target, sklearn's mixed discrete/continuous estimator is slow:
45-55x slower on low-cardinality features, and about 900x at n=1e4 or 106 s
(projected) at n=1e5 on high-cardinality ones.

The exception is discrete features with a discrete target, where sklearn falls back
to the plug-in estimator. There the two are close (1-3x).

`pymutualinfo` also handles NaN natively (about 1.4x the NaN-free time) and takes string
columns directly. Neither is possible in sklearn.

`n_jobs > 1` only pays off from roughly n >= 1e4 or p >= 100. For tiny inputs, the
process-pool start-up dominates: at n=1e3, p=10, 8 jobs takes 12 ms versus 2 ms
serial.

### Absolute accuracy: mixed, as expected for a histogram estimator

**Discrete data: `pymutualinfo` is equal or better.**
- At large n, both match the analytic MI within 0.01 nats.
- At small n with many categories, the shuffle bias correction is much better than
  the plug-in estimate. On an 8-symbol channel at n=100, `pymutualinfo` has RMSE 0.116
  versus 0.277 for sklearn and `mutual_info_score`, which carry a +0.26 bias.

**Smooth continuous data with strong dependence: sklearn's KSG is clearly more
accurate.** `pymutualinfo` systematically underestimates because equal-width binning
loses information. For a Gaussian with rho=0.9 (true MI 0.83 nats):

| n | `pymutualinfo` bias | sklearn bias |
|---|---|---|
| 100 | -0.29 | -0.02 |
| 10,000 | -0.07 | +0.01 |

For the low-noise binary-threshold channel (eps=0.05) at n >= 1e3, sklearn's RMSE is also about 3x lower. At eps=0.25 the two are on par.

**Weak dependence and independence: `pymutualinfo` matches or beats sklearn.** For
rho <= 0.3, its RMSE is slightly lower, because the estimate has lower variance.

### Feature-selection quality: the redundancy-aware rankers are the real win

Metric: recall@k of the k informative signals. A signal counts as found when any of
its redundant copies is in the top k.

**Univariate ranking (`pymutualinfo` MI vs sklearn MI) is a wash.**
- `pymutualinfo` is better on `linear-classif` (0.97 vs 0.90).
- The two are equal on `nonlinear-reg` and `skewed-classif`.
- sklearn is slightly better on `redundant-multiclass` (0.58-0.75 vs 0.75-0.83) and
  `discrete-xor` at n=2e4.
- Both univariate rankings stall at 0.75-0.80 whenever redundant copies exist,
  because they pick the copies.

**CMIM and mRMR recover every signal where univariate MI cannot.**
- They reach 1.00 recall on `nonlinear-reg`, `skewed-classif` and
  `redundant-multiclass` at n=2e4. sklearn MI ranking gets 0.75-0.83 there.
- CMIM matches or beats sklearn MI on 8 of 10 dataset/size combinations. The exceptions are `linear-classif` at n=2e3 (0.87 vs 0.90) and `discrete-xor` at n=2e4.
- JMI is in between.

**mRMR scores low on `linear-classif` (0.43), but this is an artefact of the
metric.** There the five redundant columns are linear combinations of the
informative ones and are counted as relevant, while mRMR deliberately avoids them.

**No method finds a pure XOR interaction (`discrete-xor`).** Greedy MI criteria
cannot see a pair of features that has no marginal signal.

**Rank agreement.** On the relevant features, the Spearman correlation between the
`pymutualinfo` and sklearn MI scores is high: 0.73-0.98 on four datasets. The exception
is `redundant-multiclass` (0.30-0.52), where near-duplicate features tie. Across
all features it is only 0.4-0.8, because the order of the noise features is
arbitrary for both estimators. The top-k sets overlap 67-100%.

**Ranking cost.** `pymutualinfo` MI ranking is always the fastest option. mRMR, CMIM and
JMI are more expensive:
- At n=2e4 on continuous data they are comparable to or faster than sklearn's
  univariate MI (0.3-1.6 s vs 0.9-1.6 s).
- On small discrete data they are slower than sklearn's plug-in (0.05-0.4 s vs
  0.015-0.03 s).

### Recommendations

- Use `pymutualinfo` for speed, for large n or p, for NaN or categorical data, and for
  redundancy-aware selection. Prefer CMIM or mRMR when features may be redundant.
- When the absolute MI value matters on smooth continuous data with strong
  dependence, at small n, use a kNN (KSG) estimator. `pymutualinfo`'s histogram
  estimate is biased low there, although rankings are largely unaffected.
- Use `n_jobs=1` for small inputs (n < 1e4 and p < 100).

### Fix made during benchmarking

The NaN code path labelled missing values with a `"NaN"` string. That forced string
arrays and made it about 3x slower than the NaN-free path. It now uses integer codes
and produces the same scores (max difference 4e-15). At n=1e5, p=10 with 10% NaN,
it drops from 0.35 s to 0.11 s.

---

## Tables (medium preset)

#### Speed: Gaussian features, binary target

| n | p | n_jobs | pymutualinfo (s) | sklearn (s) | speed-up |
|---|---|---|---|---|---|
| 1,000 | 10 | 1 | 0.002 | 0.016 | 9x |
| 1,000 | 10 | 8 | 0.012 | 0.012 | 1x |
| 1,000 | 100 | 1 | 0.019 | 0.161 | 9x |
| 1,000 | 100 | 8 | 0.018 | 0.033 | 2x |
| 10,000 | 10 | 1 | 0.009 | 0.140 | 16x |
| 10,000 | 10 | 8 | 0.014 | 0.033 | 2x |
| 10,000 | 100 | 1 | 0.104 | 1.393 | 13x |
| 10,000 | 100 | 8 | 0.033 | 0.210 | 6x |
| 100,000 | 10 | 1 | 0.085 | 1.815 | 21x |
| 100,000 | 10 | 8 | 0.031 | 0.402 | 13x |
| 100,000 | 100 | 1 | 0.843 | 18.5 | 22x |
| 100,000 | 100 | 8 | 0.156 | 2.711 | 17x |
| 1,000,000 | 10 | 1 | 0.952 | 22.1 | 23x |
| 1,000,000 | 10 | 8 | 0.249 | 5.026 | 20x |
| 1,000,000 | 100 | 1 | 9.474 | >60s (~222s) |  |
| 1,000,000 | 100 | 8 | 1.884 | 34.8 | 18x |
| 10,000 | 1000 | 8 | 0.157 | 2.066 | 13x |

`>cap` = sklearn projected beyond the 60s cap from a 2-column probe and not run.

#### Speed: data and target variants (p=10, n_jobs=1)

| data | target | n | pymutualinfo (s) | sklearn (s) | speed-up |
|---|---|---|---|---|---|
| gaussian | binary | 10,000 | 0.009 | 0.140 | 16x |
| gaussian | multiclass | 10,000 | 0.009 | 0.149 | 16x |
| gaussian | continuous | 10,000 | 0.010 | 0.251 | 25x |
| t3 | binary | 10,000 | 0.009 | 0.139 | 15x |
| t3 | multiclass | 10,000 | 0.010 | 0.148 | 15x |
| t3 | continuous | 10,000 | 0.011 | 0.251 | 22x |
| lognormal | binary | 10,000 | 0.008 | 0.139 | 17x |
| lognormal | multiclass | 10,000 | 0.009 | 0.148 | 17x |
| lognormal | continuous | 10,000 | 0.010 | 0.249 | 25x |
| lowcard | binary | 10,000 | 0.002 | 0.008 | 3x |
| lowcard | multiclass | 10,000 | 0.002 | 0.008 | 3x |
| lowcard | continuous | 10,000 | 0.003 | 0.146 | 45x |
| ids | binary | 10,000 | 0.005 | 0.012 | 2x |
| ids | multiclass | 10,000 | 0.006 | 0.013 | 2x |
| ids | continuous | 10,000 | 0.006 | 5.465 | 926x |
| float32 | binary | 10,000 | 0.009 | 0.140 | 16x |
| float32 | multiclass | 10,000 | 0.009 | 0.149 | 16x |
| float32 | continuous | 10,000 | 0.010 | 0.251 | 25x |
| mixed | binary | 10,000 | 0.013 | 0.081 | 6x |
| mixed | multiclass | 10,000 | 0.009 | 0.079 | 9x |
| mixed | continuous | 10,000 | 0.010 | 0.206 | 20x |
| nan | binary | 10,000 | 0.010 | unsupported (NaN) |  |
| nan | multiclass | 10,000 | 0.010 | unsupported (NaN) |  |
| nan | continuous | 10,000 | 0.011 | unsupported (NaN) |  |
| gaussian | binary | 100,000 | 0.085 | 1.815 | 21x |
| gaussian | multiclass | 100,000 | 0.085 | 1.813 | 21x |
| gaussian | continuous | 100,000 | 0.095 | 2.785 | 29x |
| t3 | binary | 100,000 | 0.089 | 1.825 | 21x |
| t3 | multiclass | 100,000 | 0.090 | 1.808 | 20x |
| t3 | continuous | 100,000 | 0.151 | 3.492 | 23x |
| lognormal | binary | 100,000 | 0.079 | 1.813 | 23x |
| lognormal | multiclass | 100,000 | 0.079 | 1.813 | 23x |
| lognormal | continuous | 100,000 | 0.090 | 2.773 | 31x |
| lowcard | binary | 100,000 | 0.044 | 0.055 | 1x |
| lowcard | multiclass | 100,000 | 0.025 | 0.041 | 2x |
| lowcard | continuous | 100,000 | 0.032 | 1.780 | 55x |
| ids | binary | 100,000 | 0.048 | 0.074 | 2x |
| ids | multiclass | 100,000 | 0.058 | 0.091 | 2x |
| ids | continuous | 100,000 | 0.058 | >60s (~106s) |  |
| float32 | binary | 100,000 | 0.084 | 1.826 | 22x |
| float32 | multiclass | 100,000 | 0.086 | 1.812 | 21x |
| float32 | continuous | 100,000 | 0.096 | 3.024 | 31x |
| mixed | binary | 100,000 | 0.078 | 0.933 | 12x |
| mixed | multiclass | 100,000 | 0.078 | 0.923 | 12x |
| mixed | continuous | 100,000 | 0.123 | 5.282 | 43x |
| nan | binary | 100,000 | 0.117 | unsupported (NaN) |  |
| nan | multiclass | 100,000 | 0.118 | unsupported (NaN) |  |
| nan | continuous | 100,000 | 0.124 | unsupported (NaN) |  |

#### Accuracy against analytic MI (nats)

| case | setting | n | true MI | fast bias | fast sd | fast RMSE | sk bias | sk sd | sk RMSE | plug-in RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | rho=0.0 | 100 | -0.000 | +0.026 | 0.037 | 0.046 | +0.025 | 0.043 | 0.050 |  |
| gaussian | rho=0.3 | 100 | 0.047 | -0.005 | 0.052 | 0.052 | +0.014 | 0.064 | 0.066 |  |
| gaussian | rho=0.6 | 100 | 0.223 | -0.071 | 0.084 | 0.110 | -0.014 | 0.086 | 0.087 |  |
| gaussian | rho=0.9 | 100 | 0.830 | -0.290 | 0.100 | 0.306 | -0.023 | 0.092 | 0.095 |  |
| channel | k=2,eps=0.1 | 100 | 0.368 | -0.001 | 0.080 | 0.080 | +0.004 | 0.079 | 0.079 | 0.079 |
| channel | k=2,eps=0.4 | 100 | 0.020 | -0.007 | 0.013 | 0.015 | -0.003 | 0.016 | 0.016 | 0.016 |
| channel | k=8,eps=0.2 | 100 | 1.190 | -0.038 | 0.110 | 0.116 | +0.259 | 0.099 | 0.277 | 0.277 |
| threshold | eps=0.05 | 100 | 0.495 | -0.076 | 0.059 | 0.096 | +0.037 | 0.057 | 0.068 |  |
| threshold | eps=0.25 | 100 | 0.131 | -0.008 | 0.047 | 0.048 | +0.019 | 0.062 | 0.065 |  |
| gaussian | rho=0.0 | 1,000 | -0.000 | +0.005 | 0.008 | 0.009 | +0.010 | 0.013 | 0.016 |  |
| gaussian | rho=0.3 | 1,000 | 0.047 | -0.008 | 0.016 | 0.018 | -0.001 | 0.021 | 0.021 |  |
| gaussian | rho=0.6 | 1,000 | 0.223 | -0.046 | 0.020 | 0.050 | -0.001 | 0.022 | 0.022 |  |
| gaussian | rho=0.9 | 1,000 | 0.830 | -0.132 | 0.028 | 0.135 | +0.007 | 0.029 | 0.030 |  |
| channel | k=2,eps=0.1 | 1,000 | 0.368 | +0.002 | 0.020 | 0.020 | +0.002 | 0.020 | 0.020 | 0.020 |
| channel | k=2,eps=0.4 | 1,000 | 0.020 | +0.001 | 0.006 | 0.006 | +0.002 | 0.006 | 0.006 | 0.006 |
| channel | k=8,eps=0.2 | 1,000 | 1.190 | +0.018 | 0.042 | 0.046 | +0.041 | 0.041 | 0.058 | 0.058 |
| threshold | eps=0.05 | 1,000 | 0.495 | -0.037 | 0.023 | 0.044 | +0.002 | 0.015 | 0.015 |  |
| threshold | eps=0.25 | 1,000 | 0.131 | -0.008 | 0.014 | 0.016 | +0.000 | 0.019 | 0.019 |  |
| gaussian | rho=0.0 | 10,000 | -0.000 | +0.002 | 0.002 | 0.003 | +0.004 | 0.004 | 0.006 |  |
| gaussian | rho=0.3 | 10,000 | 0.047 | -0.004 | 0.005 | 0.006 | +0.002 | 0.008 | 0.008 |  |
| gaussian | rho=0.6 | 10,000 | 0.223 | -0.021 | 0.006 | 0.022 | +0.002 | 0.010 | 0.010 |  |
| gaussian | rho=0.9 | 10,000 | 0.830 | -0.066 | 0.008 | 0.066 | +0.006 | 0.012 | 0.013 |  |
| channel | k=2,eps=0.1 | 10,000 | 0.368 | +0.001 | 0.006 | 0.006 | +0.001 | 0.006 | 0.006 | 0.006 |
| channel | k=2,eps=0.4 | 10,000 | 0.020 | -0.000 | 0.002 | 0.002 | -0.000 | 0.002 | 0.002 | 0.002 |
| channel | k=8,eps=0.2 | 10,000 | 1.190 | -0.002 | 0.013 | 0.013 | +0.001 | 0.012 | 0.012 | 0.012 |
| threshold | eps=0.05 | 10,000 | 0.495 | -0.019 | 0.008 | 0.020 | -0.002 | 0.005 | 0.006 |  |
| threshold | eps=0.25 | 10,000 | 0.131 | -0.003 | 0.005 | 0.006 | +0.002 | 0.005 | 0.005 |  |

#### Feature selection: informative-signal recall@k (mean over seeds)

| dataset | n | pymutualinfo MI | pymutualinfo mRMR | pymutualinfo CMIM | pymutualinfo JMI | sklearn MI |
|---|---|---|---|---|---|---|
| discrete-xor | 2,000 | 0.33 | 0.44 | 0.33 | 0.33 | 0.33 |
| discrete-xor | 20,000 | 0.33 | 0.33 | 0.33 | 0.33 | 0.44 |
| linear-classif | 2,000 | 0.97 | 0.43 | 0.87 | 1.00 | 0.90 |
| linear-classif | 20,000 | 0.97 | 0.43 | 1.00 | 1.00 | 0.90 |
| nonlinear-reg | 2,000 | 0.80 | 1.00 | 0.87 | 0.80 | 0.80 |
| nonlinear-reg | 20,000 | 0.80 | 1.00 | 1.00 | 0.80 | 0.80 |
| redundant-multiclass | 2,000 | 0.58 | 1.00 | 1.00 | 0.83 | 0.75 |
| redundant-multiclass | 20,000 | 0.75 | 1.00 | 1.00 | 1.00 | 0.83 |
| skewed-classif | 2,000 | 0.75 | 1.00 | 1.00 | 0.75 | 0.75 |
| skewed-classif | 20,000 | 0.75 | 1.00 | 1.00 | 0.75 | 0.75 |

#### Feature selection: mean time per ranking (s)

| dataset | n | pymutualinfo MI | pymutualinfo mRMR | pymutualinfo CMIM | pymutualinfo JMI | sklearn MI |
|---|---|---|---|---|---|---|
| discrete-xor | 2,000 | 0.005 | 0.077 | 0.133 | 0.129 | 0.025 |
| discrete-xor | 20,000 | 0.023 | 0.385 | 0.730 | 0.706 | 0.049 |
| linear-classif | 2,000 | 0.020 | 0.226 | 0.411 | 0.392 | 0.195 |
| linear-classif | 20,000 | 0.102 | 1.250 | 2.597 | 2.324 | 2.272 |
| nonlinear-reg | 2,000 | 0.012 | 0.085 | 0.190 | 0.195 | 0.198 |
| nonlinear-reg | 20,000 | 0.080 | 0.504 | 1.174 | 1.133 | 2.332 |
| redundant-multiclass | 2,000 | 0.017 | 0.158 | 0.307 | 0.302 | 0.242 |
| redundant-multiclass | 20,000 | 0.092 | 0.900 | 1.924 | 1.770 | 1.897 |
| skewed-classif | 2,000 | 0.012 | 0.086 | 0.152 | 0.160 | 0.133 |
| skewed-classif | 20,000 | 0.059 | 0.516 | 0.955 | 0.952 | 1.436 |

#### Rank agreement between pymutualinfo MI and sklearn MI scores

| dataset | n | Spearman (all features) | Spearman (relevant features) | top-k overlap |
|---|---|---|---|---|
| discrete-xor | 2,000 | 0.80 | 0.91 | 0.67 |
| discrete-xor | 20,000 | 0.73 | 0.85 | 0.78 |
| linear-classif | 2,000 | 0.46 | 0.92 | 0.90 |
| linear-classif | 20,000 | 0.58 | 0.98 | 0.90 |
| nonlinear-reg | 2,000 | 0.58 | 0.85 | 0.93 |
| nonlinear-reg | 20,000 | 0.55 | 0.96 | 0.87 |
| redundant-multiclass | 2,000 | 0.50 | 0.52 | 0.83 |
| redundant-multiclass | 20,000 | 0.36 | 0.30 | 0.67 |
| skewed-classif | 2,000 | 0.50 | 0.73 | 0.83 |
| skewed-classif | 20,000 | 0.44 | 0.97 | 1.00 |

