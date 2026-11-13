"""Evaluation designs: which pool items get gold labels.

Every design draws m items *with replacement* from the pool using
    q_t(i) = alpha * p_U(i) + (1 - alpha) * g_t(i),      p_U(i) = 1/n,
and records q_t(I_t) at draw time, so the importance weight is w_t = p_U(I_t) / q_t(I_t).

Families for the proxy part g:
  uniform  : alpha is forced to 1 (plain random evaluation)
  topk     : g uniform over the proxy top-K  (zero mass elsewhere)
  rankexp  : g(i) proportional to exp(-rank_z(i) / K)
  adaptive : batches; g starts as rankexp and is refit after each batch as
             g proportional to sqrt(pi_hat(z)), pi_hat(z) = P_hat(Y > tau | z) (logistic in z).
Common random numbers: all designs consume the same uniforms u (inverse-CDF sampling).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pool import Pool

FAMILIES = ("uniform", "topk", "rankexp", "adaptive")


@dataclass(frozen=True)
class Design:
    name: str
    family: str = "uniform"
    alpha: float = 1.0
    K: int = 500
    batches: int = 10          # adaptive only
    tau_level: float = 1e-3    # adaptive only: refit threshold = weighted quantile at this survival level

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")

    @property
    def effective_alpha(self) -> float:
        return 1.0 if self.family == "uniform" else self.alpha


def proxy_part(pool: Pool, family: str, K: int) -> np.ndarray:
    n = pool.n
    if family == "uniform":
        return np.full(n, 1.0 / n)
    if family == "topk":
        g = np.zeros(n)
        g[pool.order_z[: min(K, n)]] = 1.0 / min(K, n)
        return g
    if family in ("rankexp", "adaptive"):
        g = np.exp(-pool.rank_z / float(K))
        return g / g.sum()
    raise ValueError(family)


def mix(g: np.ndarray, alpha: float) -> np.ndarray:
    n = len(g)
    return alpha / n + (1.0 - alpha) * g


def inverse_cdf_draw(q: np.ndarray, u: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(q)
    cdf /= cdf[-1]
    idx = np.searchsorted(cdf, u, side="right")
    return np.minimum(idx, len(q) - 1)


@dataclass
class Draws:
    idx: np.ndarray      # drawn item indices (length m, with repeats)
    q: np.ndarray        # q_t(I_t) recorded at draw time
    n: int

    @property
    def w(self) -> np.ndarray:
        return 1.0 / (self.n * self.q)


def draw(pool: Pool, design: Design, u: np.ndarray) -> Draws:
    if design.family == "adaptive":
        return _draw_adaptive(pool, design, u)
    g = proxy_part(pool, design.family, design.K)
    q = mix(g, design.effective_alpha)
    idx = inverse_cdf_draw(q, u)
    return Draws(idx=idx, q=q[idx], n=pool.n)


# ---------------------------------------------------------------------------
# adaptive design
# ---------------------------------------------------------------------------
def _fit_logistic(z: np.ndarray, t: np.ndarray, ridge: float = 1e-2, iters: int = 30):
    """Ridge-regularised logistic regression of t in {0,1} on (1, z) by IRLS. Returns (c0, c1)."""
    zc = (z - z.mean()) / (z.std() + 1e-12)
    X = np.column_stack([np.ones_like(zc), zc])
    beta = np.zeros(2)
    R = ridge * np.diag([0.0, 1.0])
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = p * (1 - p) + 1e-9
        H = X.T @ (W[:, None] * X) + R
        grad = X.T @ (t - p) - R @ beta
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    # back to the original z scale
    c1 = beta[1] / (z.std() + 1e-12)
    c0 = beta[0] - c1 * z.mean()
    return c0, c1


def _weighted_quantile_level(y: np.ndarray, w: np.ndarray, m: int, level: float) -> float:
    """Smallest sampled y with weighted survival (1/m) sum w 1{Y > y} <= level."""
    o = np.argsort(-y)
    ys, cw = y[o], np.cumsum(w[o]) / m
    prev = np.concatenate([[0.0], cw[:-1]])
    ok = np.nonzero(prev <= level)[0]
    return float(ys[ok.max()])


def _draw_adaptive(pool: Pool, design: Design, u: np.ndarray) -> Draws:
    m, n, alpha = len(u), pool.n, design.alpha
    edges = np.linspace(0, m, design.batches + 1).astype(int)
    g = proxy_part(pool, "adaptive", design.K)
    idx_all, q_all = [], []
    for b in range(design.batches):
        q = mix(g, alpha)
        idx = inverse_cdf_draw(q, u[edges[b]:edges[b + 1]])
        idx_all.append(idx)
        q_all.append(q[idx])  # recorded BEFORE any refit -> weights stay valid
        if b == design.batches - 1:
            break
        I = np.concatenate(idx_all)
        Y, Z = pool.y[I], pool.z[I]
        W = 1.0 / (n * np.concatenate(q_all))
        tau = _weighted_quantile_level(Y, W, len(I), design.tau_level)
        t = (Y > tau).astype(float)
        if 0 < t.sum() < len(t) and Z.std() > 0:
            c0, c1 = _fit_logistic(Z, t)
            eta = np.clip(c0 + c1 * pool.z, -30, 30)
            pi_hat = 1.0 / (1.0 + np.exp(-eta))
            g_new = np.sqrt(pi_hat)
            if np.isfinite(g_new).all() and g_new.sum() > 0:
                g = g_new / g_new.sum()
    return Draws(idx=np.concatenate(idx_all), q=np.concatenate(q_all), n=n)


# ---------------------------------------------------------------------------
# score-proportional proxy-only baseline (additive; not part of the main grid)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SoftmaxDesign:
    """Proxy part g(i) proportional to exp(z_i / T), mixed with uniform: q = alpha/n + (1 - alpha) g."""
    name: str
    alpha: float = 0.0
    T: float = 1.0

    def __post_init__(self):
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if self.T <= 0:
            raise ValueError("T must be positive")


def softmax_q(pool: Pool, design: SoftmaxDesign) -> np.ndarray:
    s = pool.z / design.T
    g = np.exp(s - s.max())
    return mix(g / g.sum(), design.alpha)


def draw_softmax(pool: Pool, design: SoftmaxDesign, u: np.ndarray) -> Draws:
    q = softmax_q(pool, design)
    idx = inverse_cdf_draw(q, u)
    return Draws(idx=idx, q=q[idx], n=pool.n)
