"""Blind-proxy blow-up: one uniform-found item at weight 1/alpha tops a top-K sample.

Weights [5.0, 0.01 x 9] on the top 10 scores make the weighted log-survival almost flat over ranks 2..10, so
the unguarded weighted line extrapolates absurdly. The guard must fall back to E3."""
import numpy as np

from tailsim.estimators import e2_raw, e2_unstable, e3_weighted_quantile, extrap_ratio, weighted_sample

M, K = 500, 10
NS = (1e4, 5e4)


def _sample():
    top = np.array([15.91, 11.56, 9.04, 8.20, 8.03, 7.96, 7.95, 7.91, 7.88, 7.85])
    rest = np.linspace(7.0, 0.1, M - K)
    y = np.concatenate([top, rest])          # one distinct task per draw
    w = np.concatenate([[5.0], np.full(K - 1, 0.01), np.full(M - K, 0.0125)])
    return y, w


def test_unguarded_e2_is_absurd():
    y, w = _sample()
    fc, info = e2_raw(y, w, M, K, NS)
    width = y[0] - y[K - 1]
    for N in NS:
        assert fc[N] - y[0] > 10 * width
        assert extrap_ratio(info, N) > 10


def test_guard_falls_back_to_e3_finite_and_bounded():
    y, w = _sample()
    fc, info = e2_raw(y, w, M, K, NS)
    ws = weighted_sample(np.arange(M), y, w)
    e3 = e3_weighted_quantile(ws, NS)
    for N in NS:
        assert e2_unstable(info, 0.2, N, 5.0)
        guarded = e3[N][0] if e2_unstable(info, 0.2, N, 5.0) else fc[N]
        assert np.isfinite(guarded)
        assert y.min() <= guarded <= y.max()
