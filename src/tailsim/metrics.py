"""Error summaries, paired bootstrap comparisons, and the pre-registered H1 decision rule."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta


def error_summary(err: np.ndarray) -> dict:
    err = np.asarray(err, dtype=float)
    fin = np.isfinite(err)
    e = err[fin]
    if len(e) == 0:
        return dict(rmse=np.nan, bias=np.nan, sd=np.nan, medae=np.nan, p90ae=np.nan,
                    under=np.nan, shortfall=np.nan, n_finite=0, n_nan=int((~fin).sum()))
    ae = np.abs(e)
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(e.mean()), sd=float(e.std(ddof=1)) if len(e) > 1 else np.nan,
                medae=float(np.median(ae)), p90ae=float(np.quantile(ae, 0.9)),
                under=float(np.mean(e < 0)), shortfall=float(np.mean(np.maximum(-e, 0.0))),
                n_finite=int(len(e)), n_nan=int((~fin).sum()))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def cp_lower(k: int, n: int, conf: float) -> float:
    """One-sided Clopper-Pearson lower bound on a binomial share."""
    return 0.0 if k == 0 else float(beta.ppf(1 - conf, k, n - k + 1))


def paired_bootstrap(err_ref: np.ndarray, err_m: np.ndarray, B: int = 1000, seed: int = 0, level: float = 0.95,
                     delta: float = 0.02) -> dict:
    """Paired (same trials) bootstrap over trials. Differences are oriented so that a POSITIVE
    d_rmse means the method beats the reference, and a POSITIVE d_under / d_shortfall means the method
    under-predicts MORE than the reference.

    Also returns approximate one-sided bootstrap p-values for the three H1 components:
      p_rmse  : H0 d_rmse <= 0          (method not better on RMSE)
      p_under : H0 d_under >= delta     (method under-predicts by at least the margin more often)
      p_short : H0 d_shortfall >= 0     (method's mean shortfall is not lower)
    and their intersection-union combination p_h1 = max(p_rmse, p_under, p_short).
    Non-finite errors are NOT dropped silently: the caller must use guarded/fallback estimates,
    and n_nonfinite is reported."""
    n_nonfinite = int((~np.isfinite(np.asarray(err_ref, float)) | ~np.isfinite(np.asarray(err_m, float))).sum())
    a = np.asarray(err_ref, float)
    b = np.asarray(err_m, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    T = len(a)
    if T < 2:
        return {}
    rng = np.random.default_rng(seed)
    I = rng.integers(0, T, size=(B, T))
    A, Bm = a[I], b[I]
    d_rmse = np.sqrt((A ** 2).mean(1)) - np.sqrt((Bm ** 2).mean(1))
    d_under = (Bm < 0).mean(1) - (A < 0).mean(1)
    d_short = np.maximum(-Bm, 0).mean(1) - np.maximum(-A, 0).mean(1)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    q = lambda x: (float(np.quantile(x, lo)), float(np.quantile(x, hi)))
    pt_rmse = float(np.sqrt((a ** 2).mean()) - np.sqrt((b ** 2).mean()))
    pt_under = float((b < 0).mean() - (a < 0).mean())
    pt_short = float(np.maximum(-b, 0).mean() - np.maximum(-a, 0).mean())
    (r_lo, r_hi), (u_lo, u_hi), (s_lo, s_hi) = q(d_rmse), q(d_under), q(d_short)
    pv = lambda bad: float((1 + np.sum(bad)) / (B + 1))
    p_rmse, p_under, p_short = pv(d_rmse <= 0), pv(d_under >= delta), pv(d_short >= 0)
    return dict(d_rmse=pt_rmse, d_rmse_lo=r_lo, d_rmse_hi=r_hi,
                d_under=pt_under, d_under_lo=u_lo, d_under_hi=u_hi,
                d_shortfall=pt_short, d_shortfall_lo=s_lo, d_shortfall_hi=s_hi, n_paired=T,
                n_nonfinite=n_nonfinite, p_rmse=p_rmse, p_under=p_under, p_short=p_short,
                p_h1=max(p_rmse, p_under, p_short))


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def h1_decision(bs: dict, delta: float = 0.02) -> bool:
    """Exploratory (per-comparison, unadjusted) version of the H1 rule: RMSE better (lower CI > 0),
    under-prediction non-inferior (upper CI < delta), mean shortfall lower (upper CI <= 0).
    The confirmatory test is the Holm-adjusted p_h1 over the declared primary family (aggregate.py)."""
    if not bs:
        return False
    return bool(bs["d_rmse_lo"] > 0 and bs["d_under_hi"] < delta and bs["d_shortfall_hi"] <= 0)
