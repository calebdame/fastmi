"""Seeded synthetic datasets with exact per-feature mutual information.

Every feature is ``marginal(latent)`` where the latent is a source ``Z_s`` of the
additive model in :mod:`research.truth` (or an independent ``Z`` for noise
features). Marginal maps either are strictly increasing (MI unchanged) or
collapse parts of the latent line into point masses (zero inflation, censoring,
rounding); :func:`feature_truth` accounts for both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .truth import AdditiveModel, rounding_cells


def _bimodal_ppf():
    grid = np.linspace(-9.0, 9.0, 20001)
    cdf = 0.5 * stats.norm.cdf(grid, -3.0, 1.0) + 0.5 * stats.norm.cdf(grid, 3.0, 1.0)
    return lambda u: np.interp(u, cdf, grid)


_BIMODAL = _bimodal_ppf()


@dataclass(frozen=True)
class Marginal:
    """A latent-to-feature map.

    ``cells`` are latent intervals mapped to one value; ``zero_inflation`` is the
    probability that the value is replaced by 0 independently of everything.
    ``cells_fn`` computes cells that depend on nothing but the map itself.
    """

    name: str
    injective: bool = True
    zero_inflation: float = 0.0

    def apply(self, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        u = stats.norm.cdf(z)
        n = self.name
        if n == "gauss":
            x = z.copy()
        elif n == "uniform":
            x = u
        elif n == "exp":
            x = np.exp(z)
        elif n == "lognormal2":
            x = np.exp(2.0 * z)
        elif n == "cube":
            x = z**3
        elif n == "t3":
            x = stats.t.ppf(u, 3)
        elif n == "cauchy":
            x = stats.cauchy.ppf(u)
        elif n == "pareto":
            x = stats.pareto.ppf(u, 1.2)
        elif n == "bimodal":
            x = _BIMODAL(u)
        elif n == "large_offset":
            x = 1e7 + 1e3 * z
        elif n in {"zi30_exp", "zi70_exp"}:
            x = np.exp(z)
        elif n == "zi50_gauss":
            x = z.copy()
        elif n == "censor_hi20":
            x = np.minimum(z, stats.norm.ppf(0.8))
        elif n == "censor_lo40":
            x = np.maximum(np.exp(z), np.exp(stats.norm.ppf(0.4)))
        elif n == "round_8":
            x = np.round(z * 1.25)
        elif n == "binary":
            x = (z > 0.3).astype(float)
        elif n == "int_counts":
            x = np.round(30000.0 * np.exp(0.8 * z))
        elif n == "int_rank_id":
            x = np.argsort(np.argsort(z, kind="stable"), kind="stable").astype(float)
        elif n == "round_tenth":
            x = np.round(np.exp(z), 1)
        else:  # pragma: no cover
            raise ValueError(n)
        if self.zero_inflation:
            x = np.where(rng.random(z.size) < self.zero_inflation, 0.0, x)
        return x.astype(np.float64)

    def cells(self) -> list[tuple[float, float]]:
        n = self.name
        if n == "censor_hi20":
            return [(float(stats.norm.ppf(0.8)), np.inf)]
        if n == "censor_lo40":
            return [(-np.inf, float(stats.norm.ppf(0.4)))]
        if n == "round_8":
            cuts = (np.arange(-12, 12) + 0.5) / 1.25
            return rounding_cells(cuts)
        if n == "binary":
            return rounding_cells(np.array([0.3]))
        if n == "round_tenth":
            # round(exp(z), 1): cuts where exp(z) crosses k/10 + 0.05.
            cuts = np.log(np.arange(0, 3000) / 10.0 + 0.05)
            cells = rounding_cells(cuts)
            # Cells narrower than 0.02 in latent units change the truth by
            # < 1e-4 nats; treat them as continuous.
            return [c for c in cells if c[1] - c[0] > 0.02]
        return []


MARGINALS = {
    m.name: m
    for m in [
        Marginal("gauss"),
        Marginal("uniform"),
        Marginal("exp"),
        Marginal("lognormal2"),
        Marginal("cube"),
        Marginal("t3"),
        Marginal("cauchy"),
        Marginal("pareto"),
        Marginal("bimodal"),
        Marginal("large_offset"),
        Marginal("zi30_exp", zero_inflation=0.3),
        Marginal("zi70_exp", zero_inflation=0.7),
        Marginal("zi50_gauss", zero_inflation=0.5),
        Marginal("censor_hi20", injective=False),
        Marginal("censor_lo40", injective=False),
        Marginal("round_8", injective=False),
        Marginal("binary", injective=False),
        Marginal("int_counts"),
        Marginal("int_rank_id"),
        Marginal("round_tenth", injective=False),
    ]
}

CONTINUOUS_SHAPES = [
    "gauss", "uniform", "exp", "lognormal2", "cube", "t3", "cauchy", "pareto",
    "bimodal", "large_offset",
]
POINT_MASS_SHAPES = ["zi30_exp", "zi70_exp", "zi50_gauss", "censor_hi20", "censor_lo40"]
DISCRETE_SHAPES = ["round_8", "binary", "int_counts", "int_rank_id", "round_tenth"]
MIXED_POOL = CONTINUOUS_SHAPES + POINT_MASS_SHAPES + DISCRETE_SHAPES

SCENARIOS = {
    # Control: every feature Gaussian, linear signals.
    "gauss_linear": dict(pool=["gauss"], gfuncs=["linear"]),
    # Realistic: mixed marginals, linear signals.
    "mixed_linear": dict(pool=MIXED_POOL, gfuncs=["linear"]),
    # Mixed marginals and nonlinear signals.
    "mixed_nonlinear": dict(
        pool=MIXED_POOL, gfuncs=["linear", "square", "abs", "sin", "tanh", "step", "cubic"]
    ),
    # Continuous but skewed / heavy-tailed marginals only.
    "heavy_tails": dict(
        pool=["lognormal2", "cauchy", "pareto", "t3", "cube", "gauss"], gfuncs=["linear", "tanh"]
    ),
}


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    truth: np.ndarray
    target_type: str
    source: np.ndarray  # source index per feature, -1 for noise
    marginal: list[str]
    redundant: np.ndarray


def make_dataset(
    scenario: str,
    n: int,
    seed: int,
    *,
    target: str = "continuous",
    n_sources: int = 12,
    n_noise: int = 16,
    p_redundant: float = 0.5,
) -> Dataset:
    """Draw a dataset for *scenario* with exact per-feature MI.

    *target* is ``"continuous"`` (Y itself), ``"skewed"`` (exp of standardised
    Y, same truth), ``"binary"`` (Y above its 70% quantile) or ``"multiclass"``
    (Y quartiles).
    """
    spec = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    coefs = rng.uniform(0.15, 1.0, n_sources)
    gfuncs = [str(rng.choice(spec["gfuncs"])) for _ in range(n_sources)]
    model = _cached_model(tuple(np.round(coefs, 12)), tuple(gfuncs))
    Z = rng.standard_normal((n, n_sources))
    from .truth import G_FUNCS

    signal = sum(coefs[s] * G_FUNCS[gfuncs[s]](Z[:, s]) for s in range(n_sources))
    Y = signal + rng.standard_normal(n)

    if target in {"continuous", "skewed"}:
        thresholds = None
        y = Y if target == "continuous" else np.exp(Y / np.std(Y) * 1.5)
        target_type = "continuous"
    elif target == "binary":
        thresholds = model.class_thresholds([0.7])
        y = (Y > thresholds[0]).astype(np.int64)
        target_type = "binary"
    elif target == "multiclass":
        thresholds = model.class_thresholds([0.25, 0.5, 0.75])
        y = np.searchsorted(thresholds, Y).astype(np.int64)
        target_type = "classification"
    else:
        raise ValueError(target)

    cols, truth, source, marg, redundant = [], [], [], [], []

    def add(latent, s, m, red_sd):
        mobj = MARGINALS[m]
        cols.append(mobj.apply(latent, rng))
        cells = mobj.cells() if not red_sd else []
        if s < 0:
            truth.append(0.0)
        elif thresholds is None:
            truth.append(model.mi_continuous(s, cells=cells, zero_inflation=mobj.zero_inflation, redundant_sd=red_sd))
        else:
            truth.append(model.mi_classes(s, thresholds, cells=cells, zero_inflation=mobj.zero_inflation, redundant_sd=red_sd))
        source.append(s)
        marg.append(m)
        redundant.append(bool(red_sd))

    pool = spec["pool"]
    injective_pool = [m for m in pool if MARGINALS[m].injective]
    for s in range(n_sources):
        add(Z[:, s], s, str(rng.choice(pool)), 0.0)
        if gfuncs[s] == "linear" and rng.random() < p_redundant:
            red_sd = 0.6
            add(Z[:, s] + red_sd * rng.standard_normal(n), s, str(rng.choice(injective_pool)), red_sd)
    for _ in range(n_noise):
        add(rng.standard_normal(n), -1, str(rng.choice(pool)), 0.0)

    order = rng.permutation(len(cols))
    X = np.column_stack(cols)[:, order]
    return Dataset(
        X=X,
        y=y,
        truth=np.maximum(np.asarray(truth)[order], 0.0),
        target_type=target_type,
        source=np.asarray(source)[order],
        marginal=[marg[i] for i in order],
        redundant=np.asarray(redundant)[order],
    )


_MODEL_CACHE: dict = {}


def _cached_model(coefs: tuple, gfuncs: tuple) -> AdditiveModel:
    key = (coefs, gfuncs)
    if key not in _MODEL_CACHE:
        if len(_MODEL_CACHE) > 64:
            _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = AdditiveModel(np.array(coefs), list(gfuncs), sigma=1.0)
    return _MODEL_CACHE[key]
