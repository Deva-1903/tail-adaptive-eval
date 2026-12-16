"""Candidate pool U: gold scores (hidden), proxy scores (free), rare flags (analysis only)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .distributions import MixtureSpec
from .proxy import ProxySpec, make_proxy


@dataclass
class Pool:
    y: np.ndarray        # gold scores
    z: np.ndarray        # proxy scores
    rare: np.ndarray     # rare-mode flags (never used by methods)
    order_z: np.ndarray  # item indices sorted by proxy, most suspicious first
    rank_z: np.ndarray   # rank_z[i] = position of item i in order_z (0 = most suspicious)
    y_desc: np.ndarray   # gold scores sorted descending (for oracle quantiles)

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def n_rare(self) -> int:
        return int(self.rare.sum())


def make_pool(rng: np.random.Generator, mix: MixtureSpec, proxy: ProxySpec, n: int) -> Pool:
    y, rare = mix.sample(rng, n)
    z = make_proxy(rng, y, rare, mix, proxy)
    return pool_from_scores(y, z, rare)


def pool_from_scores(y: np.ndarray, z: np.ndarray, rare: np.ndarray) -> Pool:
    n = len(y)
    order_z = np.argsort(-z, kind="stable")
    rank_z = np.empty(n, dtype=np.int64)
    rank_z[order_z] = np.arange(n)
    y_desc = -np.sort(-y)
    return Pool(y=y, z=z, rare=rare, order_z=order_z, rank_z=rank_z, y_desc=y_desc)


def pool_quantile(y_desc: np.ndarray, N: float) -> float:
    """Pool one-in-N quantile Q_U(N) = inf{s : S_U(s) <= 1/N}.

    S_U(s) = #{y_i > s}/n <= 1/N  <=>  #{y_i > s} <= floor(n/N) =: c, whose infimum is the
    (c+1)-th largest score, i.e. y_desc[c] (0-indexed).
    """
    n = len(y_desc)
    c = int(np.floor(n / N + 1e-12))
    return float(y_desc[min(c, n - 1)])
