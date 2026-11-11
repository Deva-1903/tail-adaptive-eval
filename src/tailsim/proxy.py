"""Cheap proxy scores and proxy-quality metrics.

Proxy model: z_i = b_i + sigma * eta_i, eta_i ~ N(0, 1), where b_i = y_i for common tasks and for
rare tasks the proxy "detects" (probability `detect`). Undetected rare tasks get b_i ~ F0, i.e. the
proxy sees them as ordinary (detect = 0 is the proxy-blind setting).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .distributions import MixtureSpec


@dataclass(frozen=True)
class ProxySpec:
    sigma: float = 1.0
    detect: float = 1.0

    def __post_init__(self):
        if self.sigma < 0 or not 0.0 <= self.detect <= 1.0:
            raise ValueError("need sigma >= 0 and detect in [0, 1]")


def make_proxy(rng: np.random.Generator, y: np.ndarray, rare: np.ndarray,
               mix: MixtureSpec, spec: ProxySpec) -> np.ndarray:
    base = y.copy()
    blind = rare & (rng.random(len(y)) >= spec.detect)
    n_blind = int(blind.sum())
    if n_blind:
        base[blind] = mix.bulk_sample(rng, n_blind)
    return base + spec.sigma * rng.standard_normal(len(y))


def recall_at_k(rank_z: np.ndarray, rare: np.ndarray, K: int) -> float:
    """Fraction of rare tasks that sit in the proxy top-K."""
    n_rare = int(rare.sum())
    if n_rare == 0:
        return float("nan")
    return float((rank_z[rare] < K).sum() / n_rare)


def auroc(rank_z: np.ndarray, rare: np.ndarray) -> float:
    """P(proxy of a random rare task > proxy of a random common task) (Mann-Whitney)."""
    n = len(rank_z)
    n1 = int(rare.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    asc_rank = (n - 1 - rank_z[rare]).astype(float)  # 0 = smallest proxy
    u = asc_rank.sum() - n1 * (n1 - 1) / 2.0
    return float(u / (n1 * n0))


def spearman(y: np.ndarray, rank_z: np.ndarray) -> float:
    n = len(y)
    ry = np.empty(n)
    ry[np.argsort(-y, kind="stable")] = np.arange(n)
    return float(np.corrcoef(ry, rank_z)[0, 1])
