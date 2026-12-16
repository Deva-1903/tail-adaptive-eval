"""Forecasters of the one-in-N quantile Q(N) from m (possibly weighted) gold draws.

E1     Unweighted inverse-OLS (Jones et al. 2025 / Schwarzer & Niekum 2026). Sort the m DRAWS (repeats
       count separately), regress the Weibull log-positions log(j/(m+1)) on the top-k scores, and invert
       the line at log(1/N). Correct only for uniform designs; "naive" for proxy-guided ones.
       Invalid-fit policy: if the top-k draws have < 2 distinct scores (zero spread), the line is
       undefined; report the sample maximum and flag `degenerate`.
E2raw  Importance-weighted inverse-OLS (our proposed extension). Same draw-level top-k, but position j
       uses the cumulative WEIGHT of the j highest draws: log(C_j/(m+1)), C_j = sum_{l<=j} w_(l).
       With all weights equal to 1, C_j = j, so E2raw == E1 exactly (including repeated draws).
       This is a proposed estimator to be evaluated, not a theorem: unbiased survival estimates at fixed
       thresholds do not make the fitted line or the extrapolated quantile unbiased.
E2     Guarded hybrid: E2raw unless the fit is unstable for that N, then E3. Unit-free tests (any fires):
       fewer than 3 distinct scores; a non-finite or non-negative slope; a fitted slope much flatter than
       the endpoint secant, |a| (x_1 - x_k) / (l_k - l_1) < min_secant_ratio; or over-extrapolation,
       (l_1 + log N) / (l_k - l_1) > max_extrap_ratio, i.e. the target log-survival lies more than
       max_extrap_ratio fit-window widths beyond the deepest fit point. (Uniform E1 extrapolates
       log(N/(m+1)) / log(k) window widths: 1.3 at N=1e4 and 2.0 at N=5e4 for m=500, k=10.)
E3     Weighted empirical quantile: Q_hat = inf{s : (1/m) sum_t w_t 1{Y_t > s} <= 1/N}.
       `resolved` is an operational diagnostic: the 1/N level lies below the mass of the top sampled
       item, so Q_hat is below the sample maximum. It does not certify accuracy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def inverse_ols(x: np.ndarray, logS: np.ndarray):
    """Fit logS = a x + b by OLS. Returns (a, b); nan if x has no spread.

    "No spread" is tested on the scores themselves (max == min), not on sxx: for k identical scores
    x.mean() is generally not exactly x, so sxx comes out around 1e-30 instead of 0 and an `sxx <= 0`
    test alone lets a meaningless slope through."""
    if len(x) < 2 or x.max() == x.min():
        return float("nan"), float("nan")
    xb, lb = x.mean(), logS.mean()
    sxx = float(((x - xb) ** 2).sum())
    if sxx <= 0:
        return float("nan"), float("nan")
    a = float(((x - xb) * (logS - lb)).sum()) / sxx
    return a, float(lb - a * xb)


def forecast_from_line(a: float, b: float, N: float) -> float:
    if not np.isfinite(a) or a == 0:
        return float("nan")
    return -(math.log(N) + b) / a


def forward_ols_forecast(x: np.ndarray, logS: np.ndarray, N: float) -> float:
    """Classic Gumbel-plot direction: regress x on logS, predict x at logS = -log N."""
    xb, lb = x.mean(), logS.mean()
    sll = float(((logS - lb) ** 2).sum())
    beta = float(((x - xb) * (logS - lb)).sum()) / sll
    return xb + beta * (-math.log(N) - lb)


def weibull_logpos(k: int, m: int) -> np.ndarray:
    return np.log(np.arange(1, k + 1) / (m + 1.0))


def _top_k_draws(y_draws: np.ndarray, w: np.ndarray, k: int):
    """Top-k draws (descending, repeats kept) and the cumulative weight of the j highest draws."""
    order = np.argsort(-y_draws, kind="stable")
    kk = min(k, len(order))
    return y_draws[order[:kk]], np.cumsum(w[order[:kk]])


# ---------------------------------------------------------------------------
def e1_unweighted(y_draws: np.ndarray, m: int, k: int, Ns) -> dict:
    """Returns {N: (Q_hat, degenerate)}."""
    x, _ = _top_k_draws(y_draws, np.ones_like(y_draws), k)
    a, b = inverse_ols(x, weibull_logpos(len(x), m))
    if not np.isfinite(a):
        return {N: (float(x[0]), True) for N in Ns}
    return {N: (forecast_from_line(a, b, N), False) for N in Ns}


def e2_raw(y_draws: np.ndarray, w: np.ndarray, m: int, k: int, Ns):
    """Unguarded weighted inverse-OLS. Returns ({N: forecast}, fit_info)."""
    x, C = _top_k_draws(y_draws, w, k)
    logS = np.log(C / (m + 1.0))
    a, b = inverse_ols(x, logS)
    dx, dl = float(x[0] - x[-1]), float(logS[-1] - logS[0])
    ratio = abs(a) * dx / dl if (np.isfinite(a) and dx > 0 and dl > 0) else float("nan")
    info = dict(a=a, distinct=len(np.unique(x)), secant_ratio=ratio, l_deep=float(logS[0]), window=dl)
    return {N: forecast_from_line(a, b, N) for N in Ns}, info


def extrap_ratio(info: dict, N: float) -> float:
    """How many fit-window widths (in log-survival) the 1/N target lies beyond the deepest fit point."""
    if not info["window"] > 0:
        return float("inf")
    return max(0.0, info["l_deep"] + math.log(N)) / info["window"]


def e2_unstable(info: dict, min_secant_ratio: float, N: float | None = None, max_extrap_ratio: float = float("inf")) -> bool:
    a, r = info["a"], info["secant_ratio"]
    bad = info["distinct"] < 3 or not np.isfinite(a) or a >= 0 or not np.isfinite(r) or r < min_secant_ratio
    if N is not None:
        bad = bad or extrap_ratio(info, N) > max_extrap_ratio
    return bool(bad)


def e2_guarded(e2r: dict, info: dict, e3: dict, N: float, min_secant_ratio: float,
               max_extrap_ratio: float) -> tuple[float, bool]:
    """E2 at target N: the line forecast, or E3 if the fit is unstable. Returns (Q_hat, guard_fired)."""
    guard = e2_unstable(info, min_secant_ratio, N, max_extrap_ratio)
    return (e3[N][0] if guard else e2r[N]), guard


@dataclass
class WeightedSample:
    y: np.ndarray   # unique sampled gold scores, descending
    C: np.ndarray   # cumulative aggregated weight over unique items
    m: int


def weighted_sample(idx: np.ndarray, y_pool: np.ndarray, w: np.ndarray) -> WeightedSample:
    uniq, inv = np.unique(idx, return_inverse=True)
    W = np.bincount(inv, weights=w)
    yu = y_pool[uniq]
    o = np.argsort(-yu, kind="stable")
    return WeightedSample(y=yu[o], C=np.cumsum(W[o]), m=len(idx))


def _read_off(ws: WeightedSample, denom: float, Ns) -> dict:
    """Deepest sampled item whose survival mass strictly above it is <= 1/N. Returns {N: (Q_hat, resolved)}."""
    prev = np.concatenate([[0.0], ws.C[:-1]]) / denom
    out = {}
    for N in Ns:
        j = int(np.nonzero(prev <= 1.0 / N)[0].max())
        out[N] = (float(ws.y[j]), j >= 1)
    return out


def e3_weighted_quantile(ws: WeightedSample, Ns) -> dict:
    """Returns {N: (Q_hat, resolved)}."""
    return _read_off(ws, ws.m, Ns)


def kish_ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum())


def e3_selfnorm(ws: WeightedSample, Ns) -> dict:
    """E3 with a self-normalised survival estimate: S_hat(s) = sum_t w_t 1{Y_t > s} / sum_t w_t.

    Same read-off as E3. Returns {N: (Q_hat, resolved)}. Equals E3 when all weights are 1."""
    return _read_off(ws, ws.C[-1], Ns)
