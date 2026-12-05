# Binning and bias correction for histogram MI

Branch `experiments/binning`. This study looks at where the Freedman-Diaconis (FD) rule
fails as a binning rule for mutual information, and compares fixes. The main criterion
is ranking quality: ordering features by MI correctly, precision@k of the informative
features and Spearman correlation with the true MI order. Absolute error is reported as
a secondary criterion. Every number below is reproducible with the commands in
[Reproducing](#reproducing). Full tables are in `research/results/tables_full.md`.

## Summary

- **FD has three failure modes, all large:**
  - It falls back to raw values. When FD asks for at least as many bins as there are
    distinct values, `discretize` returns the raw values, so every row becomes its own
    category. The shuffle correction then cancels the signal exactly, and the score is
    about 0. This happens with heavy tails (Cauchy, Pareto), with a large point mass
    (zero inflation; IQR about 0) and with high-cardinality integer columns, which are
    never binned. At n=5000 and rho=0.6, the estimate/truth ratio is 0.06 for Cauchy and
    zero-inflated Gaussian, 0.01 for integer counts and 0.00 for integer IDs.
  - It uses equal-width bins over the range. Skewed columns put almost all rows in a few
    bins: the ratio is 0.54 for lognormal(sigma=2), 0.26 for Pareto and 0.67 for x^3.
  - Its bin count depends on the shape of each feature. At n=3000, FD uses 15 bins for a
    uniform, 37 for a Gaussian, 153 for a lognormal and 279 for a cube of the *same*
    latent variable. Each bin count gives a different discretisation loss and noise
    level, so FD scores depend on the marginal shape as well as on the dependence, and
    rankings across features become unreliable.
- **Fix: rank-based ("hybrid") equal-frequency bins with a common bin count
  `k = ceil(n^(1/3) / 2)` and a deterministic bias correction.**
  - Bins are taken on ranks, so the scores do not change under any monotone transform
    of a column.
  - Every feature gets the same `k`, which removes the shape dependence.
  - Each heavy point mass (zero inflation, censoring caps) gets a bin of its own.
  - The bias correction is Miller-Madow, switching to a 10-permutation mean when the
    table is sparse.
- **Ranking results on 800 synthetic datasets with exact ground truth:**
  - Spearman with the true MI rises from 0.58 to 0.85, and precision@k from 0.69 to 0.90.
  - sklearn's KSG gets 0.67 and 0.74, KSG on ranks 0.68 and 0.75.
  - The proposed default ties the adaptive Darbellay-Vajda partition (0.85 and 0.90,
    continuous targets only) at a quarter of its cost.
  - Selection improves for every ranker. Weighted source coverage of the first 10 picks:
    mRMR 0.86 → 0.97, CMIM 0.85 → 0.95, JMI 0.80 → 0.89.
- **Speed:** the proposed default is **about 2x faster** than FD for scores
  (n=1e5, p=50: 0.25 s vs 0.50 s) and for the rankers (CMIM 0.17 s vs 0.31 s per run).
  It is about 50x faster than sklearn's KSG.
- **Absolute MI:** across all marginals the RMSE improves 2-7x over FD (n=5000: 0.044 vs
  0.185). The bin count that ranks best is coarse, though, so it still underestimates
  strong smooth dependence (rho=0.9: bias -0.13 vs FD's -0.27).
  - For absolute values, use `n_bins="cbrt"` (RMSE 0.019 at n=5000) or, at n >= 5000,
    `n_bins="2cbrt"` (0.010).
  - Otherwise use sklearn's KSG on rank-transformed data, the most accurate absolute
    estimator tested: RMSE 0.010 at n=5000, bias within 0.003 at every rho.
- **Recommendation (implemented on this branch):**
  - The default changes to `binning="hybrid"`, `n_bins="half_cbrt"`,
    `bias_correction="auto"`.
  - Integer columns with up to 32 distinct values stay categories.
  - The new `discrete_features` argument marks nominal columns, such as label-encoded
    strings or IDs, which are then never binned.

## Setup

### Ground truth

`research/truth.py` computes exact MI for an additive model. The sources
`Z_1..Z_S ~ N(0,1)` are independent and the target is
`Y = sum_s a_s g_s(Z_s) + eps`. Here `g` is linear, square, abs, sin(2z), tanh(2z), a
step, or a scaled cube.

- For a feature that is a function of one source, `I(Z_s; Y) = h(Y) - h(Y - a_s g_s(Z_s))`.
  All densities are tabulated on a 65,536-point grid and convolved with FFTs.
- Point masses are handled exactly. Latent intervals that collapse to one value, as in
  censoring or rounding, enter through the mixture entropy of `Y` given the cell. Zero
  inflation that does not depend on the other variables multiplies the MI by
  `1 - pi`.
- Noisy redundant copies `Z_s + 0.6 eta` of linear sources are covered.
- Binary targets (above the 70% quantile) and quartile classes are covered.
- `validate()` checks the result against the Gaussian closed form (within 2e-4 nats),
  the redundant-copy closed form, and Monte Carlo for a binary target and for a censored
  feature.

### Feature marginals (`research/datasets.py`)

Twenty maps from a latent variable to a feature. Strictly monotone maps leave the MI
unchanged. The others create point masses with exact truth.

| Family | Marginals |
|---|---|
| Continuous | gauss, uniform, exp, lognormal (sigma=2), x^3, t3, Cauchy, Pareto(1.2), bimodal mixture, `1e7 + 1e3 z` |
| Point mass | zero-inflated 30% and 70% (lognormal), zero-inflated 50% (Gaussian), capped at the 80% quantile, floored at the 40% quantile (detection limit) |
| Discrete | rounded to about 9 levels, binary, integer counts `round(30000 e^(0.8 z))`, integer rank IDs, `round(e^z, 1)` |

### Benchmarks

| Benchmark | What it measures | Size |
|---|---|---|
| Ranking (`run_ranking`) | 12 sources, each with one feature and half of the linear ones with a redundant copy, plus 16 noise features (about 31 features). Four scenarios (all-Gaussian/linear control, mixed/linear, mixed/nonlinear, heavy tails), four targets (continuous, skewed continuous, binary, 4 classes), n from 300 to 30,000, 10 seeds. | 800 datasets, 44 estimators |
| Absolute (`run_absolute`) | One feature per marginal at rho in {0, 0.3, 0.6, 0.9}, continuous, skewed or binary target, n from 200 to 100,000, 12 seeds. Plus k-ary symmetric channels. | 720 tasks |
| Selection (`run_selection`) | Every linear source has a redundant copy. Weighted source coverage of the first 10 picks for MI ranking, mRMR, CMIM and JMI. | 144 datasets |
| Bin count (`run_kbias`, `--suite ksweep`) | Null calibration, an ordering test at equal true MI, exact discretisation loss and a sweep of `k = ceil(c n^(1/3))`. | |
| Speed (`run_speed`) | `discretize` and end-to-end scoring, single process, idle machine. | |

Estimator names read `method[n_bins]/correction`. `+ints` means that integer columns with
more than 64 values are binned. The legacy rule never bins integer columns.

## 1. Failure modes of the FD rule

![estimate / truth by marginal](fig_marginals.png)

Mean estimate divided by the true MI at rho=0.6, n=5000, continuous target (12 seeds):

| Marginal | FD (current) | Scott | Knuth | Proposed | hybrid[cbrt] MM | sklearn KSG | KSG on ranks |
|---|---|---|---|---|---|---|---|
| gauss | 0.87 | 0.92 | 0.94 | 0.90 | 0.96 | 1.00 | 1.01 |
| uniform | 0.90 | 0.92 | **0.00** | 0.90 | 0.96 | 1.00 | 1.01 |
| exp | 0.85 | 0.86 | 0.77 | 0.90 | 0.96 | 1.00 | 1.01 |
| lognormal2 | **0.54** | **0.38** | **0.45** | 0.90 | 0.96 | 0.93 | 1.01 |
| cube | 0.67 | 0.82 | 0.84 | 0.90 | 0.96 | 0.99 | 1.01 |
| Cauchy | **0.06** | **0.34** | **0.27** | 0.90 | 0.96 | 0.87 | 1.01 |
| Pareto | **0.26** | **0.28** | **0.33** | 0.90 | 0.96 | 0.88 | 1.01 |
| zero-inflated 50% Gaussian | **0.06** | 0.82 | 0.58 | 0.83 | 0.94 | 1.03 | 1.03 |
| zero-inflated 70% lognormal | **0.40** | 0.56 | 0.66 | 0.72 | 0.86 | 0.95 | 1.06 |
| floored at 40% | 0.81 | 0.79 | 0.83 | 0.92 | 0.97 | 1.00 | 1.02 |
| integer counts | **0.01** | 0.91 | 0.89 | 0.90 | 0.96 | 1.01 | 1.01 |
| integer IDs | **0.00** | 0.91 | **0.00** | 0.90 | 0.96 | 1.00 | 1.01 |
| rounded (9 levels) | 0.96 | 0.97 | 0.97 | 0.93 | 0.99 | 0.99 | 0.99 |

Every strictly monotone marginal gets the identical ratio under the rank-based rules.
That is the invariance that makes rankings robust to marginal shape.

### Mechanisms

1. **Raw-value fallback (the out-of-memory guard).** The guard added in the audit keeps
   the raw values when `range / FD_width >= n_unique`. That is safe for memory but
   catastrophic for MI: every row becomes its own category, the plug-in MI equals
   `H(Y)` for both the real and the shuffled target, and the corrected score is 0.

   FD labels per marginal (n_unique when the fallback is hit):

   | n | gauss | uniform | lognormal2 | cube | Cauchy | Pareto | ZI 50% Gaussian | int counts |
   |---|---|---|---|---|---|---|---|---|
   | 300 | 13 | 7 | 32 | 60 | **300** | 28 | 75 | **299** |
   | 3,000 | 37 | 15 | 153 | 279 | **3,000** | **3,000** | 1,484 | **2,942** |
   | 30,000 | 93 | 32 | 640 | 1,019 | **30,000** | **30,000** | 5,677 | **24,751** |

   - Heavy tails make the range grow like n, not like `sqrt(log n)`. So a Cauchy column
     hits the fallback at every n, and a Pareto column from about n=3000 on. Rankings
     therefore get *worse* with more data for those columns.
   - With exactly 50% point mass, the IQR is 0 or tiny. At small n the rule gives one
     bin (score 0); at large n it gives thousands of mostly-empty bins.
   - Integer-valued columns are never binned. Counts, prices in cents and ordinal IDs
     lose all their signal once they have more than a few hundred values.
2. **Equal width under skew.** For the lognormal, 95% of the rows fall in the first few
   of 153 bins, so the dependence in the bulk is barely resolved (ratio 0.54). Robust
   widths (MAD, Qn) do not help, because the problem is the range. Scott's wider bins
   are even worse on skew (0.38).
3. **Bin count depends on shape.** Even without the fallback, the effective resolution
   differs between features, as the table above shows (15 to 279 bins for the same
   latent variable). Section 3 shows why that alone reorders features.
4. **Strong smooth dependence.** At rho=0.9, FD's bias is -0.27 nats over all marginals
   and -0.07 for a clean Gaussian at n=1e4, which matches `benchmarks/RESULTS.md`.
   This is discretisation loss. The proposed rule halves it, and `n_bins="cbrt"` or
   `"2cbrt"` nearly remove it (section 5).

### Other failure modes checked

| Case | Effect |
|---|---|
| Censoring/caps | The FD ratio drops to 0.81-0.89. Hybrid gives the cap its own bin: 0.92-0.97. |
| Multimodal | FD is fine (0.91). Equal-width rules work on bimodal data. |
| Low-cardinality integers | Unaffected under every rule (they stay categories). |
| Very small n (200-300) | FD's Spearman is 0.36. The proposed default gets 0.67. FD's per-feature bin counts (13-60 at n=300) are far too many. |
| Very large n | FD bin counts grow like `n^(1/3) * range / IQR`, so the bins for heavy tails grow faster than n_unique and hit the fallback. Rank bins grow like `n^(1/3)` whatever the shape. |

## 2. Ranking

![ranking quality vs n](fig_ranking.png)

Mean over the 800 datasets (scenarios × targets × n × seeds):

| Estimator | Spearman | Kendall | Precision@k | Top-10 overlap | NDCG@10 |
|---|---|---|---|---|---|
| fd/shuffle (current) | 0.577 | 0.480 | 0.687 | 0.667 | 0.754 |
| fd, integer columns binned | 0.613 | 0.512 | 0.706 | 0.698 | 0.794 |
| scott | 0.713 | 0.594 | 0.791 | 0.787 | 0.882 |
| MAD width | 0.707 | 0.591 | 0.786 | 0.795 | 0.886 |
| Qn width | 0.708 | 0.592 | 0.785 | 0.792 | 0.886 |
| doane | 0.664 | 0.546 | 0.766 | 0.738 | 0.833 |
| knuth | 0.687 | 0.570 | 0.780 | 0.765 | 0.843 |
| shimazaki | 0.676 | 0.559 | 0.771 | 0.759 | 0.837 |
| fd capped at `2 n^(1/3)` | 0.658 | 0.541 | 0.759 | 0.741 | 0.837 |
| uniform width, `k = n^(1/3)` | 0.651 | 0.534 | 0.758 | 0.726 | 0.825 |
| quantile `k = n^(1/3)` / shuffle | 0.811 | 0.702 | 0.861 | 0.880 | 0.954 |
| hybrid `k = n^(1/3)` / shuffle | 0.811 | 0.702 | 0.860 | 0.879 | 0.954 |
| hybrid `k = n^(1/3)` / Miller-Madow | 0.834 | 0.727 | 0.877 | 0.892 | 0.961 |
| hybrid `k = 2 n^(1/3)` / shuffle | 0.751 | 0.642 | 0.816 | 0.827 | 0.912 |
| **hybrid `k = n^(1/3)/2` / auto (proposed)** | **0.849** | **0.744** | **0.898** | **0.908** | **0.965** |
| Darbellay-Vajda (continuous targets only) | 0.847 | 0.744 | 0.901 | 0.894 | 0.962 |
| sklearn KSG | 0.666 | 0.565 | 0.737 | 0.756 | 0.877 |
| sklearn KSG on ranks | 0.677 | 0.575 | 0.749 | 0.757 | 0.884 |

On continuous targets only, where Darbellay-Vajda (DV) applies, the proposed default and
DV are tied: Spearman 0.847 for both, precision@k 0.895 vs 0.901.

### Spearman by scenario and target

| Estimator | Gaussian/linear | Heavy tails | Mixed/linear | Mixed/nonlinear | Binary | Continuous | Multiclass | Skewed |
|---|---|---|---|---|---|---|---|---|
| fd/shuffle (current) | 0.781 | 0.435 | 0.552 | 0.529 | 0.620 | 0.534 | 0.606 | 0.538 |
| proposed | **0.890** | **0.867** | **0.873** | **0.768** | **0.851** | **0.847** | **0.852** | **0.847** |
| sklearn KSG | 0.701 | 0.687 | 0.682 | 0.596 | 0.661 | 0.672 | 0.674 | 0.658 |
| sklearn KSG on ranks | 0.706 | 0.697 | 0.680 | 0.626 | 0.671 | 0.682 | 0.674 | 0.682 |

The proposed default wins even in the all-Gaussian control (0.89 vs 0.78). The cause
there is not shape but bin count: FD uses about `2.9 n^(1/3)` bins on a Gaussian, which
is too noisy for ranking (section 3). Precision@k at n=10,000 is 0.98 for the proposed
default, 0.74 for FD and 0.80 for KSG. Noise features score `0.0001 ± 0.0020` under the
proposed default, versus `-0.0001 ± 0.0080` under FD and `+0.006 ± 0.008` under KSG.
That lower spread is why precision@k is higher.

### Why sklearn KSG ranks worse here than in `benchmarks/RESULTS.md`

That benchmark uses mostly Gaussian-like features. In this benchmark half the features
have heavy tails, point masses or integer values, which hurt KSG (Cauchy 0.87, Pareto
0.88, ties in zero-inflated columns), and many signals are weak. KSG also has more
variance on noise features. On the `compare_sklearn` datasets the new default is equal
or better on univariate recall@k: linear-classif 0.97 → 1.00 (sklearn 0.90). It is
slightly lower on redundant-multiclass at n=2e4 (0.75 → 0.67, sklearn 0.83), where the
ranking picks among near-duplicate copies. See
`results/compare_sklearn_{legacy,new}_defaults.md`.

## 3. How the bin count biases rankings

![bin count](fig_bin_count.png)

1. **Plug-in bias grows like `(kx-1)(ky-1)/2n`.** At n=1000 a 32x32 table has a null
   bias of 0.48 nats (measured 0.56), more than twice the true MI of a rho=0.6 pair.
   Without correction, rankings follow the bin count: FD with no correction gets
   Spearman 0.34. With equal truths and bins of 4 vs 32, the 32-bin feature wins 100%
   of the time at every n.
2. **The corrections remove the mean but not the noise.** The standard deviation of a
   null estimate is about `sqrt(2 df) / 2n`. With the shuffle correction it is larger,
   because it adds a second noisy plug-in estimate.

   | n=1000 | 2x8 sd | 8x8 sd | 32x32 mean | 32x32 sd |
   |---|---|---|---|---|
   | theory `sqrt(2df)/2n` | 0.0019 | 0.0049 | 0 | 0.022 |
   | one shuffle (current) | 0.0027 | 0.0075 | -0.003 | 0.026 |
   | mean of 10 shuffles | 0.0021 | 0.0053 | -0.001 | 0.018 |
   | Miller-Madow | 0.0020 | 0.0050 | **+0.268** | 0.023 |

   - Miller-Madow is the cheapest, adds no noise and is deterministic, but it
     under-corrects sparse tables (fewer than about 5 rows per cell): the 32x32
     null above keeps +0.27 of the +0.48 bias.
   - The permutation mean stays unbiased in sparse tables.
   - `auto` originally used Miller-Madow when `n >= 5 * occupied cells` and the
     permutation mean otherwise. It now blends the two between 3 and 8 rows per
     occupied cell ([Bias correction on small discrete tables](#bias-correction-on-small-discrete-tables)).
     On the continuous benchmark data it is identical to Miller-Madow; it only
     changes sparse, many-category inputs.
3. **Discretisation loss depends on k, and with FD k depends on shape.** Exact loss for
   a bivariate Gaussian with equal-frequency bins (fraction of the MI retained):

   | k | 2 | 4 | 8 | 16 | 32 | 64 |
   |---|---|---|---|---|---|---|
   | rho=0.3 | 0.40 | 0.74 | 0.89 | 0.95 | 0.98 | 0.99 |
   | rho=0.9 | 0.34 | 0.65 | 0.84 | 0.93 | 0.97 | 0.99 |

   With FD, a uniform column gets about 15 bins and a cube of the same variable about
   280. Even after bias correction, the many-bin feature wins whenever the truths are
   equal: with bins of 4 vs 32, P(32-bin feature scores higher) is 0.84-1.00 at
   n >= 3000 for every correction. With a common k, every continuous feature loses the
   same fraction for a given copula. That fraction decreases monotonically with the
   dependence, so **the order of the true MI is preserved even though the absolute
   values are low.**
4. **Choice of k.** For `k = ceil(c n^(1/3))` with Miller-Madow, mean Spearman is:

   | c | 0.35 | 0.5 | 0.7 | 1.0 | 1.4 |
   |---|---|---|---|---|---|
   | Spearman | 0.856 | 0.849 | 0.850 | 0.829 | 0.804 |
   | Precision@k | 0.904 | 0.896 | 0.892 | 0.870 | 0.853 |

   There is a plateau for c in [0.35, 0.7]. c=0.5 (`"half_cbrt"`) sits in the middle and
   has clearly lower absolute error than 0.35. A fixed k is worse at the ends: `k=4`
   falls behind at large n, and `k=12` or Sturges fall behind at small n.
5. **Null-normalised scores** (chi-square z-score 0.834, 10-shuffle z-score 0.824) give
   no gain over Miller-Madow MI (0.834) with the same binning. Once every feature has
   the same k, MI and significance order are nearly the same. The z-scores are not in
   nats and cost more, so they are not recommended.

## Integer columns: ordinal or nominal?

Integer-valued columns with more than 32 distinct values are ambiguous. They may be
ordinal (counts, amounts), where rank bins keep the signal, or nominal (codes, IDs),
where rank bins mix unrelated codes. The default chosen above always binned them.
Now, with `discrete_features="auto"`, each such column uses the view with the larger
bias-corrected MI with the target: its values as categories, or rank bins. Both views
underestimate the same MI, so the larger estimate is the better one.
`pairwise_mutual_information` has no target and chooses per pair. An explicit
`discrete_features` turns the choice off.

**Mixed-cardinality benchmark** (`python -m research.run_discrete --preset full`). The class is drawn first
and every feature is conditionally independent given it, so each feature's MI with the
class is exact. Each dataset has 24 nominal categorical columns with 2-200
Zipf-distributed levels (integer codes in arbitrary order) and 12 continuous columns
(half lognormal); about 30% of each kind is noise. Binary and 5-class targets, 12 seeds
each. Spearman with the true MI:

| Estimator | n=100 | 300 | 1,000 | 3,000 | 10,000 | Mean | Precision@k |
|---|---|---|---|---|---|---|---|
| fd/shuffle (legacy) | 0.670 | 0.826 | 0.931 | 0.954 | 0.979 | 0.872 | 0.878 |
| integer columns always binned | 0.576 | 0.752 | 0.831 | 0.905 | 0.933 | 0.799 | 0.889 |
| **default (view chosen by MI)** | **0.774** | **0.865** | **0.945** | 0.953 | 0.981 | **0.903** | **0.896** |
| `discrete_features` set to the true mask | 0.772 | 0.863 | 0.945 | 0.953 | 0.981 | 0.903 | 0.894 |
| sklearn, `discrete_features` set (n <= 3000) | 0.473 | 0.614 | 0.756 | 0.860 | | | |

The choice matches passing the true categorical mask, and is clearly better than the
legacy rule, which kept every integer column as categories.

**Ordinal integers.** `round(c n / 100 · e^(0.8 z))` with a Gaussian partner at rho=0.6,
20 seeds. Estimate/truth for each view:

| n | Distinct values / n | Categories | Rank bins | Default |
|---|---|---|---|---|
| 3,000 | 0.03 | 1.04 | 0.89 | 1.04 |
| 3,000 | 0.06 | 0.73 | 0.89 | 0.89 |
| 3,000 | 0.14 | 0.56 | 0.89 | 0.89 |
| 3,000 | 0.32 | 0.32 | 0.89 | 0.89 |
| 3,000 | 0.83 | 0.05 | 0.89 | 0.89 |
| 300 | 0.31 | 0.41 | 0.70 | 0.70 |

With raw categories, ordinal signal disappears as the share of distinct values grows.
No cardinality threshold separates the two cases, but picking the larger estimate
does. On the ordinal-integer datasets of the main ranking benchmark (mixed scenarios,
n=300-10,000), the choice costs nothing: Spearman 0.803 vs 0.805 with integer columns
always binned.

**Guard.** The choice is only made with corrections that stay unbiased on very sparse
tables: `auto`, `shuffle`, `shuffle_mean` and `expected`. Miller-Madow, the entropy
estimators and no correction leave most of the plug-in bias of a near-unique raw
column, so it would look highly informative. A first version without the guard
dropped mRMR source coverage with `bias_correction="miller_madow"` from 0.97 to 0.90.
With these corrections, integer columns with more than 32 values are binned as before.

**Cost.** Each ambiguous column needs one extra MI evaluation. A noise integer column
with more than 32 levels gets the larger of two noisy null estimates, a small upward
bias that did not change any ranking metric above.

## 4. Selection (mRMR, CMIM, JMI)

Weighted source coverage of the first 10 picks (true MI of the distinct sources covered,
relative to the best possible), 144 datasets:

| Config | MI | mRMR | CMIM | JMI | CMIM s/run |
|---|---|---|---|---|---|
| fd/shuffle (current) | 0.813 | 0.862 | 0.845 | 0.797 | 0.31 |
| hybrid `n^(1/3)` / shuffle | 0.885 | 0.957 | 0.935 | 0.885 | 0.24 |
| hybrid `n^(1/3)` / Miller-Madow | 0.884 | 0.964 | 0.917 | 0.880 | 0.18 |
| **hybrid `n^(1/3)/2` / auto (proposed)** | 0.887 | **0.971** | 0.945 | 0.888 | **0.17** |
| hybrid `n^(1/3)/2` / one shuffle | 0.887 | 0.966 | 0.949 | 0.894 | 0.22 |
| hybrid `n^(1/3)/2` / 10 shuffles | 0.889 | 0.969 | **0.962** | 0.894 | 0.69 |

- CMIM's conditional terms use tables of `k x (k * classes)` cells. Those are sparse
  enough that the permutation mean helps it a little (0.962 vs 0.945), at 4x the cost.
  Pass `bias_correction="shuffle_mean"` if that trade is worth it.
- Encoded class labels are never binned in the rankers, so classification targets with
  many classes are safe under every rule.

## Bias correction on small discrete tables

`bias_correction="auto"` used to switch from the permutation mean to Miller-Madow at 5
rows per occupied cell. Near that threshold it flipped between two estimates with
opposite biases: the 8-symbol channel at n=100 had RMSE 0.181, worse than a single
shuffle. It now blends the two linearly between 3 and 8 rows per occupied cell
(`AUTO_RULE = "blend:3:8"`). The permutation term uses `ceil(10 (1 - w))` permutations
when its weight is `1 - w`. A new `bias_correction="jackknife"` computes the delete-one
jackknife of the plug-in entropies in closed form.

**Absolute error** (`python -m research.run_discrete --preset full`, corrections part, 40 seeds,
n=50-3000). `channel` covers k-ary symmetric channels (k=2-32, error 0.05/0.3/0.7);
`zipf` covers 5-100-level Zipf categories against a binary class. RMSE against exact
MI:

| Correction | Channel, all n | Channel, n <= 300 | Zipf, all n | Zipf, n <= 300 |
|---|---|---|---|---|
| shuffle (legacy) | 0.507 | 0.651 | 0.047 | 0.060 |
| shuffle_mean | 0.507 | 0.651 | 0.040 | 0.051 |
| expected | 0.507 | 0.650 | 0.040 | 0.049 |
| miller_madow | 0.423 | 0.541 | 0.133 | 0.171 |
| none | 0.453 | 0.573 | 0.161 | 0.206 |
| grassberger | 0.312 | 0.401 | 0.100 | 0.128 |
| chao_shen | 0.229 | 0.292 | 0.075 | 0.096 |
| jackknife | 0.356 | 0.458 | 0.104 | 0.134 |
| auto, switch at 5 (before) | 0.481 | 0.619 | 0.042 | 0.054 |
| **auto, blend 3-8 (now)** | **0.476** | **0.614** | 0.041 | 0.052 |

- No correction wins everywhere.
  - The permutation null overestimates the bias under strong dependence; the
    32-symbol channel at n=300 is -0.62 nats off.
  - Miller-Madow and the entropy estimators under-correct sparse weak dependence.
  - Chao-Shen is best on channels but second-worst on Zipf categories, which are the
    usual feature-selection case.
- For ranking, the permutation mean is the safe choice for sparse tables. On the
  mixed-cardinality ranking benchmark with the true categorical mask, Spearman with
  the true MI is: `shuffle_mean` 0.906, `auto` 0.903, `shuffle` 0.887, jackknife 0.849,
  Grassberger 0.842, Chao-Shen 0.841, Miller-Madow 0.809.

**Choosing the blend** (`python -m research.run_auto_rules --preset full`; main benchmark: mixed scenarios,
n=300-10,000, 5 seeds; 8-symbol channel: n=100, 300 seeds):

| Rule | Main benchmark Spearman | CMIM coverage | 8-symbol channel RMSE | CMIM, nonlinear-reg, n=2e4 |
|---|---|---|---|---|
| switch at 5 (before) | 0.798 | 0.940 | 0.181 | 0.38 s |
| blend 2-6 | 0.798 | 0.935 | 0.170 | 0.38 s |
| **blend 3-8** | 0.798 | 0.936 | 0.146 | 0.54 s |
| blend 3-12 | 0.798 | 0.940 | 0.137 | 0.88 s |

- Ranking and selection quality are the same for every rule.
- A wider blend improves sparse-table accuracy but slows CMIM, whose conditional
  tables (`k x (k * classes)`) are the sparsest.
- 3-8 recovers most of the accuracy for about 40% more CMIM time on that dataset.
  mRMR and plain scoring are unaffected (their tables are well filled).
- For reference, a single shuffle has RMSE 0.145 on the 8-symbol channel.

## 5. Absolute error

![absolute RMSE](fig_absolute.png)

RMSE against exact MI over all marginals and targets, n <= 20,000:

| Estimator | n=200 | 1,000 | 5,000 | 20,000 | Bias, rho=0.9 |
|---|---|---|---|---|---|
| fd/shuffle (current) | 0.241 | 0.216 | 0.185 | 0.184 | -0.273 |
| proposed (`n^(1/3)/2`, auto) | 0.151 | 0.086 | 0.044 | 0.026 | -0.126 |
| hybrid `n^(1/3)`, Miller-Madow | 0.070 | 0.038 | 0.019 | 0.011 | -0.052 |
| hybrid `2 n^(1/3)`, Miller-Madow | 0.094 | 0.031 | 0.010 | 0.005 | -0.004 |
| sklearn KSG | 0.086 | 0.036 | 0.030 | 0.022 | -0.036 |
| sklearn KSG on ranks | **0.042** | **0.023** | **0.010** | 0.006 | **+0.001** |
| Darbellay-Vajda | 0.084 | 0.029 | 0.010 | **0.005** | -0.042 |

- For absolute values, the best histogram setting is `n_bins="cbrt"` up to a few
  thousand rows and `"2cbrt"` beyond that. `"2cbrt"` under-corrects at small n: +0.12 on
  independent pairs at n=200, because Miller-Madow breaks down in sparse tables.
- sklearn's KSG improves a lot when it is given ranks (`scipy.stats.rankdata` per
  column), because ranks remove its sensitivity to heavy tails.
- On k-ary symmetric channels, all binning rules keep the labels and only the correction
  matters. At n >= 1000 every correction is within 0.04 RMSE for k <= 8.
  - With 32 symbols at n=100 (1024 cells), every method fails: the permutation
    corrections are -1.23 nats off and Miller-Madow +0.83.
  - Grassberger and Chao-Shen are the least bad there (RMSE 0.63-0.71), but they rank
    worse on continuous data.
  - On the `compare_sklearn` 8-symbol channel at n=100, the new default has RMSE 0.161,
    versus 0.116 for the old default and 0.277 for sklearn.

## Accurate mode for absolute values

The ranking default's coarse bins underestimate strong smooth dependence (bias -0.126
at rho=0.9). `n_bins="accurate"` uses `ceil(n^(1/3))` bins below 1000 rows and
`ceil(2 n^(1/3))` from there on: finer bins once there is enough data for the bias
correction to stay reliable. It is still rank-based, so it is still invariant to
monotone transforms.

RMSE against exact MI over all marginals and targets of the absolute-error suite
(`python -m research.run_absolute --preset full --suite accurate`, 12 seeds):

| Estimator | n=200 | 1,000 | 5,000 | 20,000 | Bias at rho=0.9 |
|---|---|---|---|---|---|
| default (`half_cbrt`, auto) | 0.151 | 0.086 | 0.044 | 0.026 | -0.126 |
| `n_bins="cbrt"`, auto | 0.070 | 0.038 | 0.019 | 0.011 | -0.052 |
| `n_bins="2cbrt"`, auto | 0.098 | 0.042 | 0.0086 | 0.0045 | -0.050 |
| **`n_bins="accurate"`, auto** | 0.070 | 0.042 | **0.0086** | **0.0045** | -0.042 |
| sklearn KSG | 0.086 | 0.036 | 0.030 | 0.022 | -0.036 |
| sklearn KSG on ranks | **0.042** | **0.023** | 0.0098 | 0.0059 | **+0.001** |

- **Speed.** At n=1e5, p=50 (single process) the accurate mode takes 0.21 s, the same
  as the default. KSG on ranks takes 2.7 s at n=2e4.
- **Where KSG is better.** Below a few thousand rows, and at very strong dependence,
  KSG on rank-transformed columns stays the most accurate. It is documented as a
  recipe in `docs/mutual_information.md` and not added as an option, because it is
  10-50x slower and needs scikit-learn's neighbours code in the hot path.
- **Rankings.** For rankings, the bin-count sweep above shows that `c >= 1` in
  `k = c n^(1/3)` is noisier (Spearman 0.829 at c=1 vs 0.849 at c=0.5). The accurate
  mode is therefore not the default.

## 6. Speed

Single process, idle machine, p=50, best of 3:

| | n=2e4 binary | n=2e4 continuous | n=1e5 binary | n=1e5 continuous |
|---|---|---|---|---|
| fd/shuffle (current) | 0.100 s | 0.117 s | 0.467 s | 0.535 s |
| **proposed** | **0.039 s** | **0.057 s** | **0.205 s** | **0.246 s** |
| hybrid `n^(1/3)` / 10 shuffles | 0.128 s | 0.137 s | 0.794 s | 0.825 s |
| sklearn KSG | 2.15 s | 3.65 s | | |

- `discretize` for the rank rules is one sort, the same work FD already does inside
  `np.unique`: n=1e6 takes 34 ms with hybrid and 46 ms with FD.
- Knuth and Shimazaki cost 2-3x FD. Qn costs about 20 ms per column because of its
  subsample.
- With the proposed default the rankers are about 1.8x faster (fewer cells per table):
  - CMIM: 0.17 s vs 0.31 s per run.
  - mRMR: 0.09 s vs 0.17 s per run.
- On `compare_sklearn`'s selection datasets, the rankers are 1.5-2.2x faster.

## Speed: factorisation, imports and pairwise MI

Three changes, none of which alters results without missing values (tests compare
against the per-pair reference and the serial path):

- **O(n) factorisation.** `_mi_discrete` factorised both label arrays with
  `np.unique`, which is an argsort. Bin labels and class codes are small-range
  integers, so a `bincount`-based factorisation gives the same result about 3x faster.
  Scores at n=1e5, p=50 take 0.175 s instead of 0.205-0.246 s (single process).
- **Shared pairwise codes.** Each pair task used to carry four float columns: for p=30
  and n=1e5, 435 tasks of 3.2 MB each. The discretised columns are now one int32
  column-major code matrix. Workers get it once, through a pool initializer or
  joblib's memory map, and score chunks of pairs.
- **Lazy imports.** `import pymutualinfo` pulled in scikit-learn through the label encoder,
  `check_random_state` and the selector module, and every worker process paid for it
  again. It now takes 0.19 s instead of 0.40 s.

Timings with an idle machine (`research/results/speed_scaling_*full.csv`, best of 2):

| Case | n_jobs | Before (multiprocessing / joblib) | After (multiprocessing / joblib) |
|---|---|---|---|
| mRMR, n=1e5, p=30 | 1 | 1.02 s / 1.03 s | **0.50 s / 0.50 s** |
| mRMR, n=1e5, p=30 | 4 | 0.68 s / 0.82 s | **0.26 s / 0.31 s** |
| mRMR, n=1e5, p=30 | 8 | 0.66 s / 0.78 s | **0.22 s / 0.26 s** |
| pairwise MI, n=1e5, p=30 | 8 | 0.64 s / 0.73 s | **0.20 s / 0.26 s** |
| scores, n=1e6, p=40 | 1 | 2.13 s / 2.10 s | 1.88 s / 1.76 s |
| scores, n=1e6, p=40 | 4 | 0.83 s / 0.85 s | 0.70 s / 0.72 s |
| scores, n=1e6, p=40 | 8 | 0.90 s / 0.95 s | 0.73 s / 0.75 s |

- Univariate scoring scales to about 2.6x at 4 processes and no further. Each column
  is only about 45 ms of work at n=1e6, so process start-up and data transfer
  dominate.
- A variant that copied the matrix into shared memory did not help (0.79 s with 4
  processes) and was dropped.
- **Missing values.** With missing values, permutation corrections in pairwise MI now
  see the rows in their original order, instead of observed rows first. That changes
  a single-shuffle estimate by up to 0.02 nats; `auto` on well-filled tables
  (Miller-Madow) is unaffected.
- **Measurement.** `research/run_speed.py --scaling` should be run as a script path
  (`python research/run_speed.py --preset full --scaling`). Under `python -m`, every
  forkserver worker re-imports the `research` package, which slowed the
  multiprocessing rows by up to 6x in our runs.

## Candidates that did not make it

| Candidate | Spearman | Why not |
|---|---|---|
| Scott | 0.71 | Better than FD but still equal width, so skew and heavy tails remain (lognormal 0.38, Cauchy 0.34). |
| MAD or Qn width | 0.71 | Same as Scott. A robust scale does not fix a range dominated by tails, and both scales are 0 with more than 50% point mass. Qn is also slow. |
| Knuth, Shimazaki-Shinomoto | 0.68-0.69 | Fit density, not dependence. Both pick 1 bin for uniform columns and integer IDs (ratio 0.00). They are also 2-3x slower. |
| Sturges, Rice, Doane | 0.62-0.66 | Equal width. Doane underestimates skewed features badly. |
| FD capped at `2 n^(1/3)` | 0.66 | Removes the blow-up but keeps equal width and a shape-dependent k. |
| Plain quantile | 0.81 | Same as hybrid on ranking. On point masses it merges the mass with neighbouring values, which loses MI. Hybrid avoids that, at no extra cost. |
| Darbellay-Vajda | 0.85 | As good for ranking, and good in absolute terms. But it needs a continuous target, is 4x slower, and is pairwise only (no rankers). Worth adding later as an absolute-MI option for continuous-continuous pairs. |
| Grassberger, Chao-Shen | 0.81 | No better than Miller-Madow on continuous data. Better only on very undersampled discrete tables. |
| `expected` (exact permutation mean) | n/a | Exact, but sklearn's EMI is O(k^2 n), 0.4 s per pair at n=1e5 with 40x40 bins. Kept as an option for small tables. |
| NSB, Bayesian blocks | not run | No cheap vectorised implementation. Bayesian blocks is O(n^2) per column. |

## Interactions

Pure interactions (XOR) have no marginal MI, so MI ranking, mRMR, CMIM and JMI never
pick them: all of them start from `I(X_i; Y)`. The new
`pairwise_interaction_information(X, y)` returns
`S[i, j] = I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)` for every pair. The
interaction-aware relevance `max(I(X_i; Y), max_j S[i, j])` is a cheap screen.

Recall@k (`python -m research.run_interactions --preset full`, p=30, 10 seeds; k = number
of signals):

| Dataset | n | MI ranking | Interaction-aware | Screen time |
|---|---|---|---|---|
| discrete-xor (from `benchmarks/compare_sklearn.py`) | 2,000 | 0.33 | **1.00** | 0.03 s |
| discrete-xor | 20,000 | 0.33 | **1.00** | 0.17 s |
| continuous XOR + 2 main effects | 2,000 | 0.48 | 0.68 | 0.03 s |
| continuous XOR + 2 main effects | 20,000 | 0.53 | **1.00** | 0.19 s |
| product interaction, regression | 2,000 | 1.00 | 1.00 | 0.04 s |
| product interaction, regression | 20,000 | 1.00 | 1.00 | 0.21 s |

- **Cost.** `p (p - 1) / 2` joint MI evaluations (single process):

  | p | n=2,000 | n=20,000 |
  |---|---|---|
  | 10 | 0.004 s | 0.03 s |
  | 30 | 0.03 s | 0.33 s |
  | 100 | 0.29 s | 1.9 s |

  `candidates=` restricts the screen to pairs within a subset of columns.
- **Opt-in.** At small n, a noise pair can show a positive synergy by chance and
  would then outrank weak real features. The cost is also quadratic in p.
- **Signs.** Redundant copies get negative values: a perfect copy of a feature that
  carries the whole target has `S = -I(X; Y)`.

## Recommendation

Change the defaults (done in the last commit on this branch):

| Setting | Before | After |
|---|---|---|
| `binning` | `"fd"` | `"hybrid"` |
| `n_bins` | none | `"half_cbrt"` (`ceil(n^(1/3) / 2)`: 5 bins at n=1e3, 11 at 1e4, 24 at 1e5, 50 at 1e6) |
| `bias_correction` | `"shuffle"` (one fixed-seed permutation) | `"auto"` (Miller-Madow on well-filled tables, the mean of 10 permutations on sparse ones; blended between 3 and 8 rows per occupied cell) |
| Integer columns | never binned | categories if they have at most 32 distinct values, otherwise rank-binned |
| Encoded string columns | binned like integers | always categories (`discrete_features="auto"`) |

Why:
- Ranking quality rises sharply and consistently: every scenario, every target type,
  every n and every ranker.
- Scoring is about 2x faster.
- The FD raw-value fallback, which zeroes out heavy-tailed, zero-inflated and
  high-cardinality integer features, is gone.

### Do rankings change for typical data?

Yes, wherever features differ in shape.
- On the all-Gaussian control, the old and new orders mostly agree, but the new one is
  closer to the truth (Spearman 0.78 → 0.89).
- With skewed, heavy-tailed, zero-inflated or integer-count features, rankings change
  substantially. Those features used to be pushed to the bottom, often with a score of
  exactly 0.
- Stored scores are not comparable across versions. The new scores are lower for strong
  smooth dependence, because the coarser bins lose more of a large MI. Absolute values
  were already lossy, and the ordering is what improved.

### Escape hatches

| To get | Use |
|---|---|
| The previous behaviour exactly | `binning="fd", bias_correction="shuffle"` |
| More accurate absolute MI | `n_bins="accurate"` (see [Accurate mode](#accurate-mode-for-absolute-values)) |
| Nominal integer columns (IDs, codes) kept as categories | `discrete_features=[...]` |
| Slightly better CMIM at about 4x the cost | `bias_correction="shuffle_mean"` |

### Not covered

- Pure interactions (XOR), where univariate MI is 0 by construction (see
  [Interactions](#interactions) for an opt-in screen).
- Data with more than about 30 informative features.
- Rankers on targets with many classes; these are tested for correctness only.

## Reproducing

```bash
python -m research.truth                                   # ground-truth self-check
python -m research.run_ranking --preset full               # ~4 min on 14 workers
python -m research.run_ranking --preset full --suite ksweep
python -m research.run_absolute --preset full              # ~2 min
python -m research.run_selection --preset full             # ~1 min
python -m research.run_kbias --preset full
python -m research.run_speed --preset full                 # single process; keep the machine idle
python -m research.report                                  # tables_full.md and fig_*.png
```

Every runner also has a `--preset ci` that finishes in under a minute. All data is
seeded. The runners pin estimator options explicitly, so the results do not depend on
the package defaults.

Environment: Ryzen 7 9800X3D, Python 3.15, NumPy 2.5.5, scikit-learn 1.9.1.
