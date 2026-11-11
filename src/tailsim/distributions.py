"""Deployment score distributions: a common bulk F0 mixed with a rare high-risk mode F1.

F = (1 - eps) F0 + eps F1,   S(s) = P(Y > s) = (1 - eps) S0(s) + eps S1(s).

The target is the population one-in-N quantile Q(N) = inf{s : S(s) <= 1/N}.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

BULKS = ("exp", "normal", "lognormal")


@dataclass(frozen=True)
class MixtureSpec:
    eps: float = 2e-4
    bulk: str = "exp"          # exp: Exp(scale); normal: N(0, scale^2); lognormal: LogN(0, scale^2)
    bulk_scale: float = 1.0
    rare_mu: float = 16.0      # rare mode F1 = N(rare_mu, rare_sigma^2)
    rare_sigma: float = 1.0
    label: str = ""

    def __post_init__(self):
        if self.bulk not in BULKS:
            raise ValueError(f"bulk must be one of {BULKS}, got {self.bulk!r}")
        if not 0.0 <= self.eps < 1.0:
            raise ValueError("eps must be in [0, 1)")

    # ---- bulk F0 -------------------------------------------------------
    def bulk_sf(self, s):
        s = np.asarray(s, dtype=float)
        if self.bulk == "exp":
            return np.where(s < 0, 1.0, np.exp(-np.maximum(s, 0.0) / self.bulk_scale))
        if self.bulk == "normal":
            return stats.norm.sf(s / self.bulk_scale)
        # lognormal
        with np.errstate(divide="ignore"):
            out = stats.norm.sf(np.log(np.maximum(s, 1e-300)) / self.bulk_scale)
        return np.where(s <= 0, 1.0, out)

    def bulk_sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        if self.bulk == "exp":
            return rng.exponential(self.bulk_scale, size)
        if self.bulk == "normal":
            return rng.normal(0.0, self.bulk_scale, size)
        return rng.lognormal(0.0, self.bulk_scale, size)

    # ---- rare F1 -------------------------------------------------------
    def rare_sf(self, s):
        return stats.norm.sf((np.asarray(s, dtype=float) - self.rare_mu) / self.rare_sigma)

    # ---- mixture -------------------------------------------------------
    def sf(self, s):
        """Population survival S(s) = P(Y > s)."""
        return (1.0 - self.eps) * self.bulk_sf(s) + self.eps * self.rare_sf(s)

    def quantile_N(self, N: float) -> float:
        """Exact one-in-N quantile Q(N): the s solving S(s) = 1/N (S is continuous, decreasing)."""
        target = 1.0 / N
        lo, hi = -1.0, 1.0
        while self.sf(lo) <= target:
            lo *= 2.0
        while self.sf(hi) > target:
            hi *= 2.0
        return float(optimize.brentq(lambda s: float(self.sf(s)) - target, lo, hi, xtol=1e-10))

    def sample(self, rng: np.random.Generator, n: int):
        """Draw n i.i.d. scores. Returns (y, rare_flag)."""
        rare = rng.random(n) < self.eps
        y = self.bulk_sample(rng, n)
        n_rare = int(rare.sum())
        if n_rare:
            y[rare] = rng.normal(self.rare_mu, self.rare_sigma, n_rare)
        return y, rare
