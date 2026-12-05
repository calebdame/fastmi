"""Exact (numerical) mutual information for the synthetic benchmark models.

The ranking benchmark uses an additive model with independent standard normal
sources ``Z_1..Z_S``::

    Y = sum_s a_s * g_s(Z_s) + sigma * eps,     eps ~ N(0, 1).

A feature is a deterministic function of one source (possibly after adding
independent noise for a "redundant" copy), followed by a marginal transform.
Strictly increasing transforms do not change MI, so only the non-injective
parts of a feature map (point masses created by zero inflation, censoring or
rounding) enter the truth.

With ``R_s = Y - a_s g_s(Z_s)`` (independent of ``Z_s``),
``h(Y | Z_s = z) = h(R_s)`` for every ``z``, hence::

    I(Z_s; Y) = h(Y) - h(R_s).

All densities are tabulated on one fine grid and convolved with FFTs, so the
truth for dozens of features takes well under a second. ``validate()`` checks the
machinery against the Gaussian closed form.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

# Quadrature nodes for a standard normal source.
_Z = np.linspace(-8.5, 8.5, 34001)
_WZ = stats.norm.pdf(_Z)
_WZ /= _WZ.sum()

G_FUNCS = {
    "linear": lambda z: z,
    "square": lambda z: z**2 - 1.0,
    "abs": lambda z: np.abs(z) - np.sqrt(2.0 / np.pi),
    "sin": lambda z: np.sin(2.0 * z),
    "tanh": lambda z: np.tanh(2.0 * z),
    "step": lambda z: (z > 0.5).astype(float),
    "cubic": lambda z: z**3 / np.sqrt(15.0),
}


@dataclass
class AdditiveModel:
    """Y = sum_s a_s g_s(Z_s) + sigma * eps."""

    coefs: np.ndarray
    gfuncs: list[str]
    sigma: float = 1.0
    grid_size: int = 1 << 16
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.coefs = np.asarray(self.coefs, dtype=float)
        sd = np.sqrt(
            sum(
                (a**2) * float(np.sum(_WZ * G_FUNCS[g](_Z) ** 2) - np.sum(_WZ * G_FUNCS[g](_Z)) ** 2)
                for a, g in zip(self.coefs, self.gfuncs)
            )
            + self.sigma**2
        )
        reach = sum(abs(a) * np.max(np.abs(G_FUNCS[g](_Z[np.abs(_Z) < 6.5]))) for a, g in zip(self.coefs, self.gfuncs))
        half = max(reach, 0.0) + 9.0 * self.sigma + 4.0 * sd
        self.y = np.linspace(-half, half, self.grid_size, endpoint=False)
        self.dy = self.y[1] - self.y[0]
        self._comp_fft = [self._fft_of_masses(a * G_FUNCS[g](_Z), _WZ) for a, g in zip(self.coefs, self.gfuncs)]
        self._noise_fft = self._gauss_fft(self.sigma)
        total = self._noise_fft.copy()
        for f in self._comp_fft:
            total *= f
        self._total_fft = total
        self.pY = self._density(total)
        self.hY = self._entropy(self.pY)

    # -- grid helpers -------------------------------------------------------
    def _fft_of_masses(self, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """FFT of point masses at *values*, linearly split onto the grid (origin-centred)."""
        pos = (values - self.y[0]) / self.dy
        lo = np.floor(pos).astype(np.int64)
        frac = pos - lo
        m = np.zeros(self.grid_size)
        ok = (lo >= 0) & (lo < self.grid_size - 1)
        np.add.at(m, lo[ok], weights[ok] * (1 - frac[ok]))
        np.add.at(m, lo[ok] + 1, weights[ok] * frac[ok])
        # Shift so that y = 0 sits at index 0 for circular convolution.
        m = np.roll(m, -self.grid_size // 2)
        return np.fft.rfft(m)

    def _gauss_fft(self, sd: float) -> np.ndarray:
        freqs = np.fft.rfftfreq(self.grid_size, d=self.dy)
        return np.exp(-2.0 * (np.pi * freqs * sd) ** 2).astype(np.complex128)

    def _density(self, fft: np.ndarray) -> np.ndarray:
        m = np.fft.irfft(fft, n=self.grid_size)
        m = np.roll(m, self.grid_size // 2)
        m = np.clip(m, 0.0, None)
        return m / m.sum()

    def _entropy(self, mass: np.ndarray) -> float:
        nz = mass[mass > 0]
        return float(-np.sum(nz * np.log(nz / self.dy)))

    def residual_fft(self, s: int, extra_sd: float = 0.0) -> np.ndarray:
        f = self._noise_fft.copy()
        for j, c in enumerate(self._comp_fft):
            if j != s:
                f *= c
        if extra_sd:
            f *= self._gauss_fft(extra_sd)
        return f

    def class_thresholds(self, quantiles) -> np.ndarray:
        cdf = np.cumsum(self.pY)
        return np.interp(quantiles, cdf, self.y)

    # -- truths -------------------------------------------------------------
    def mi_continuous(
        self,
        s: int,
        *,
        cells: list[tuple[float, float]] | None = None,
        zero_inflation: float = 0.0,
        redundant_sd: float = 0.0,
    ) -> float:
        """I(feature; Y) for a feature of source *s* and a continuous target.

        *cells* are latent intervals ``(lo, hi)`` collapsed to a single value
        (censoring, rounding). *zero_inflation* is the probability that the
        feature is replaced by a constant independently of everything else.
        *redundant_sd* > 0 means the feature is ``Z_s + redundant_sd * eta``;
        only valid for a linear ``g_s``.
        """
        if redundant_sd:
            assert self.gfuncs[s] == "linear", "redundant copies need a linear source"
            v = redundant_sd**2 / (1.0 + redundant_sd**2)
            r = self._density(self.residual_fft(s, extra_sd=abs(self.coefs[s]) * np.sqrt(v)))
            mi = self.hY - self._entropy(r)
            return (1.0 - zero_inflation) * mi
        rfft = self.residual_fft(s)
        h_r = self._entropy(self._density(rfft))
        cond = 0.0
        p_cont = 1.0
        g = self.coefs[s] * G_FUNCS[self.gfuncs[s]](_Z)
        for lo, hi in cells or []:
            sel = (_Z > lo) & (_Z <= hi)
            p = float(_WZ[sel].sum())
            if p <= 0:
                continue
            p_cont -= p
            f = self._fft_of_masses(g[sel], _WZ[sel] / p) * rfft
            cond += p * self._entropy(self._density(f))
        cond += max(p_cont, 0.0) * h_r
        return (1.0 - zero_inflation) * (self.hY - cond)

    def mi_classes(
        self,
        s: int,
        thresholds: np.ndarray,
        *,
        cells: list[tuple[float, float]] | None = None,
        zero_inflation: float = 0.0,
        redundant_sd: float = 0.0,
    ) -> float:
        """I(feature; C) for C = number of *thresholds* below Y."""
        thresholds = np.sort(np.asarray(thresholds, dtype=float))
        if redundant_sd:
            assert self.gfuncs[s] == "linear"
            v = redundant_sd**2 / (1.0 + redundant_sd**2)
            r = self._density(self.residual_fft(s, extra_sd=abs(self.coefs[s]) * np.sqrt(v)))
            # Z | W = w ~ N(w / (1 + sd^2), v); W ~ N(0, 1 + sd^2).
            w = _Z * np.sqrt(1.0 + redundant_sd**2)
            shift = self.coefs[s] * w / (1.0 + redundant_sd**2)
            probs = self._class_probs(r, shift, thresholds)
            return (1.0 - zero_inflation) * self._mi_from_probs(probs, _WZ, cells=None, z=None)
        r = self._density(self.residual_fft(s))
        shift = self.coefs[s] * G_FUNCS[self.gfuncs[s]](_Z)
        probs = self._class_probs(r, shift, thresholds)
        return (1.0 - zero_inflation) * self._mi_from_probs(probs, _WZ, cells=cells, z=_Z)

    def _class_probs(self, r_mass: np.ndarray, shift: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
        cdf = np.concatenate([[0.0], np.cumsum(r_mass)])
        edges = np.concatenate([self.y - self.dy / 2, [self.y[-1] + self.dy / 2]])
        # P(R <= t - shift) for each threshold.
        F = np.stack([np.interp(t - shift, edges, cdf, left=0.0, right=1.0) for t in thresholds], axis=1)
        F = np.concatenate([np.zeros((len(shift), 1)), F, np.ones((len(shift), 1))], axis=1)
        return np.clip(np.diff(F, axis=1), 0.0, 1.0)

    @staticmethod
    def _mi_from_probs(probs, w, *, cells, z) -> float:
        def h(p):
            p = np.clip(p, 1e-300, 1.0)
            return -np.sum(np.where(p > 1e-300, p * np.log(p), 0.0), axis=-1)

        marginal = w @ probs
        cond_terms = w * h(probs)
        if cells:
            keep = np.ones(len(w), dtype=bool)
            extra = 0.0
            for lo, hi in cells:
                sel = (z > lo) & (z <= hi)
                p = w[sel].sum()
                if p <= 0:
                    continue
                keep &= ~sel
                extra += p * h((w[sel] @ probs[sel]) / p)
            cond = cond_terms[keep].sum() + extra
        else:
            cond = cond_terms.sum()
        return float(h(marginal) - cond)


def gaussian_mi(rho: float) -> float:
    return -0.5 * np.log(1.0 - rho**2)


def rounding_cells(edges_z: np.ndarray) -> list[tuple[float, float]]:
    """Cells between consecutive latent cut points (plus the two tails)."""
    e = np.concatenate([[-np.inf], np.sort(edges_z), [np.inf]])
    return [(float(a), float(b)) for a, b in zip(e[:-1], e[1:])]


def validate() -> None:
    rng = np.random.default_rng(0)
    coefs = rng.uniform(0.2, 1.0, 6)
    model = AdditiveModel(coefs, ["linear"] * 6, sigma=0.7)
    var_y = float(np.sum(coefs**2) + 0.49)
    for s in range(6):
        exact = gaussian_mi(coefs[s] / np.sqrt(var_y))
        num = model.mi_continuous(s)
        assert abs(num - exact) < 2e-4, (s, num, exact)
    # Redundant copy: W = Z + 0.5 eta, corr(W, Y) = a / sqrt(var_y * 1.25).
    exact = gaussian_mi(coefs[0] / np.sqrt(var_y * 1.25))
    assert abs(model.mi_continuous(0, redundant_sd=0.5) - exact) < 2e-4
    # Binary target at the median, linear source: compare with Monte Carlo.
    t = model.class_thresholds([0.5])
    num = model.mi_classes(0, t)
    n = 2_000_000
    Z = rng.standard_normal((n, 6))
    Y = Z @ coefs + 0.7 * rng.standard_normal(n)
    from sklearn.metrics import mutual_info_score

    zb = np.digitize(Z[:, 0], np.quantile(Z[:, 0], np.linspace(0, 1, 401)[1:-1]))
    mc = mutual_info_score(zb, Y > t[0])
    assert abs(num - mc) < 3e-3, (num, mc)
    # Censoring cell: compare with fine-binned Monte Carlo.
    cells = [(-np.inf, -0.3)]
    num = model.mi_continuous(1, cells=cells)
    zc = np.maximum(Z[:, 1], -0.3)
    k = 50
    cont = zc > -0.3
    zb = np.zeros(n, dtype=np.int64)
    zb[cont] = 1 + np.digitize(zc[cont], np.quantile(zc[cont], np.linspace(0, 1, k + 1)[1:-1]))
    yb = np.digitize(Y, np.quantile(Y, np.linspace(0, 1, k + 1)[1:-1]))
    mc = mutual_info_score(zb, yb) - k * (k - 1) / (2 * n)  # Miller-Madow
    assert abs(num - mc) < 2e-3, (num, mc)
    print("truth validation ok")


if __name__ == "__main__":
    validate()
