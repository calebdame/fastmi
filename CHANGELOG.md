# Changelog

## 0.3.0 (unreleased)

- **The import package is now `pymutualinfo`**, matching the PyPI name: `pip install pymutualinfo`, then `import pymutualinfo`. Submodules move the same way (`pymutualinfo.mutual_information`, `pymutualinfo.sklearn`, ...).
- `fastmi` (the 0.2.0 import name) and `fast_mi` (0.1.x) remain as deprecated aliases. Both re-export the public API, map every submodule, and emit a `DeprecationWarning` on import. They will be removed in a future release.
- No changes to scores, rankings or defaults.

## 0.2.0 (2026-12-04)

First public release, published on PyPI as `pymutualinfo` (imported as `fastmi`). Highlights since 0.1.0:

- **Renamed to `fastmi`.** The distribution and the import package are now
  `fastmi`, and the repository moved to `github.com/calebdame/pymutualinfo` (the old
  URL redirects). `import fast_mi` and `from fast_mi.<module> import ...` keep
  working through a deprecated alias that emits a `DeprecationWarning`; it will
  be removed in a future release.
- **Licensed under the BSD 3-Clause license.**
- **New default estimator** (equal-frequency bins on ranks with a common bin
  count, plus an automatic bias correction). Spearman correlation with the true
  MI order rises from 0.58 to 0.85 and precision@k from 0.69 to 0.90 on 800
  benchmark datasets, and scoring is about 2x faster. Scores differ from 0.1.0;
  `binning="fd", bias_correction="shuffle"` reproduces them.
- **Audit fixes**: NaN and inf handling, `target_type` in the rankers, string
  class labels, large integer IDs, CMIM/JMI joint variables, input validation.
- **New features**: estimator options (`binning`, `n_bins`, `bias_correction`,
  `discrete_features`), `n_bins="accurate"` for absolute MI values, automatic
  categorical/ordinal views of integer columns, `random_state`,
  `pairwise_interaction_information`, scikit-learn feature-name support.
- **Performance**: shared code matrices for pairwise MI, incremental CMIM,
  lazy imports, faster counting and factorisation.
- **Packaging**: project metadata and URLs, a tag-triggered release workflow
  with PyPI trusted publishing, and a lean distribution (the research and
  benchmark code is not included).

The details follow.

### Renamed

- The package is now `fastmi` (`pip install fastmi`, `import fastmi`).
  `fast_mi` remains as a deprecated alias: it re-exports the public API, maps
  every submodule (`fast_mi.mutual_information`, `fast_mi.sklearn`, ...) to
  its `fastmi` module and emits a `DeprecationWarning` on import.
- `fastmi.__version__` reports the installed version.

### License

- Released under the BSD 3-Clause license (`LICENSE`).

### Added

- `n_bins="accurate"`: finer bins (`ceil(n^(1/3))` below 1000 rows,
  `ceil(2 n^(1/3))` above) for absolute MI values rather than rankings. At
  n=5000 the RMSE against exact MI is 0.009, versus 0.044 for the ranking
  default, at the same speed.
- The sklearn selectors set `n_features_in_` and `feature_names_in_` and provide
  `get_feature_names_out`, so `set_output(transform="pandas")` works. `transform`
  checks the number of features. When CMIM thresholds leave fewer features than
  `k_features`, `fit` now warns and caps `k_features_`.
- A `random_state` argument on every public function and selector, for
  reproducible row sampling with `sample < 1`.
- `pairwise_interaction_information` returns the interaction information
  `I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)` of every feature pair, so pure
  interactions such as XOR, which have no marginal MI, can be screened.

- Estimator options on every function and selector: `binning` (Freedman-Diaconis,
  NumPy's equal-width rules, MAD/Qn widths, Knuth, Shimazaki-Shinomoto, uniform,
  `quantile`, `hybrid`, `none`), `n_bins` and `bias_correction` (`shuffle`,
  `shuffle_mean`, `miller_madow`, `auto`, `expected`, `grassberger`, `chao_shen`,
  `jackknife`, `none`). `discrete_features` marks columns whose values are
  categories and must never be binned. See `research/BINNING.md`.

### Breaking changes

- New default estimator: equal-frequency ("hybrid") bins on ranks with
  `ceil(n ** (1/3) / 2)` bins per column, where values repeated at least
  `n / n_bins` times get a bin of their own, plus the `auto` bias correction:
  Miller-Madow on well-filled tables, the mean of 10 permutations on sparse
  ones, and a linear blend between 3 and 8 rows per occupied cell. A hard switch
  flipped between two estimates with opposite biases near its threshold. The old
  Freedman-Diaconis rule returned raw values whenever it asked for at least as
  many bins as distinct values, which scored heavy-tailed, zero-inflated and
  high-cardinality integer features as about 0. Its bin counts also depended on
  each column's shape. On the benchmark in `research/`, Spearman correlation with
  the true MI order rises from 0.58 to 0.85, precision@k from 0.69 to 0.90, and
  scoring is about 2x faster. Scores change for all continuous features and are
  lower for strong dependence, because the bins are coarser. Rankings change
  wherever features differ in shape. `binning="fd", bias_correction="shuffle"`
  restores the previous behaviour exactly.
- Integer-valued columns with at most 32 distinct values are used as
  categories. A column with more may be ordinal (counts, amounts) or nominal
  (codes, IDs). With the default `discrete_features="auto"`, each such column
  uses whichever view has the larger bias-corrected MI with the target: its
  values as categories, or rank bins. Pairwise MI chooses per pair. Non-numeric
  columns encoded with `encoding=` are always used as categories. An explicit
  `discrete_features` turns the choice off; integer columns it does not list
  are then binned. The choice is only made with corrections that handle sparse
  tables (`auto` and the permutation corrections).

- `select_features_by_cmim` and `CMIMSelector` no longer accept `early_stopping`.
  Scores are now updated incrementally, which already skips the work early stopping
  used to avoid.
- Removed `fast_mi.feature_selection_legacy`. Nothing in the package used it.
- MI scores change slightly, and are more accurate, because `discretize` changed:
  - Binning is deterministic. Results used to depend on the global NumPy random
    state.
  - Bins follow `np.histogram` exactly.
  - Continuous columns with a large magnitude (above about 1e5) or a tiny scale are
    now binned. Before, every distinct value became its own category, which inflated
    their scores.
  - Rankings on typical data are stable, but stored scores from earlier versions are
    not directly comparable.

- mRMR, CMIM and JMI now honour `target_type`. With the default
  (`"binary"`) or `"classification"`, the target is used as class labels
  as-is. Previously it was always discretised as if it were continuous.
  Continuous targets therefore need `target_type="continuous"` or
  `"regression"`. A `UserWarning` flags non-integer float targets that are
  given a discrete `target_type`.

- MI scores from `select_features_by_mutual_information` and
  `pairwise_mutual_information`, and the `relevance`/`redundancy` returned by the
  rankers, are now clipped at 0. Rankings still use the unclipped estimates.
- `+inf` and `-inf` in features are now treated as missing, grouped with NaN,
  and a `UserWarning` names the affected columns. Before, any column containing an
  inf silently scored 0.

### Fixed

- mRMR, CMIM and JMI accept string and categorical class labels.

- Features are now converted to `float64` instead of `float32`. Integer columns
  above 2**24, such as large IDs, are no longer merged by rounding. Internal
  feature arrays use twice the memory.
- Any NaN in a feature crashed `pairwise_mutual_information`, mRMR, CMIM and JMI.
  NaN is now treated as its own category.
- CMIM and JMI joint variables were corrupted for negative or non-integer labels
  (`_encode_pair` collisions).
- `discretize` failed or ran out of memory on columns whose IQR is tiny relative to
  their range.
- Counting a joint table of two high-cardinality columns could allocate a huge dense
  table.
- `encode_features` no longer mutates its input. It also no longer label-encodes
  numeric columns stored as `object`.
- Invalid `target_type`, missing target values, 1-D features, empty input and invalid
  `n_jobs` now raise clear `ValueError`s. `n_jobs=-1` uses at least one worker.

### Performance

- Small-range integer labels are factorised with `bincount` instead of
  `np.unique` (3x faster for that step); scores are 10-15% faster.
- `pairwise_mutual_information`, mRMR, CMIM and JMI compute pairwise MI from one
  shared int32 code matrix instead of sending four float columns per pair to
  the workers. mRMR at n=1e5, p=30 takes 0.50 s serially (was 1.02 s) and
  0.22 s with 8 processes (was 0.66 s).
- scikit-learn and SciPy are imported lazily, and the selectors are loaded on
  first access. `import fastmi` takes 0.19 s instead of 0.40 s.
- Joint counts use `np.bincount` instead of `np.histogram2d`, about 4.5x faster.
- CMIM updates its scores incrementally, about 20x faster at p=30.
- Pairwise MI reuses discretised columns, about 2x faster.
- Removed the redundant `Counter`-based log-probability dictionaries, which were
  built with a Python loop over every row. JMI factorises each column once instead
  of once per pair. At n=1e5, p=10: JMI is 27% faster, CMIM 23% and pairwise MI 17%.
  Output is identical.
- Missing values use integer codes instead of a `"NaN"` string label, about 3x
  faster on columns with NaNs. Scores are identical.

## 0.1.0

- Initial version: histogram mutual information with a shuffle bias
  correction, pairwise MI, mRMR, CMIM and JMI rankers, label and frequency
  encoding, and scikit-learn selectors. Not published on PyPI.
