"""S2: reproduce the Schwarzer & Niekum rank-term bias for Exp(1); S8: inverse >= forward OLS."""
import math

import numpy as np
import pytest

from tailsim.estimators import e1_unweighted, forward_ols_forecast, inverse_ols, weibull_logpos


def _exp_tops(T, m, k, seed):
    rng = np.random.default_rng(seed)
    X = rng.exponential(size=(T, m))
    return -np.sort(-X, axis=1)[:, :k]


def test_s2_rank_term_bias_exp1():
    m, k, N, T = 500, 10, 5000.0, 20_000          # R = N/m = 10
    tops = _exp_tops(T, m, k, seed=2)
    rng = np.random.default_rng(3)
    fc = np.array([e1_unweighted(t, m, k, [N])[N][0] for t in tops])
    realized_max = -np.log1p(-rng.random(T) ** (1 / N))
    # S&N's limiting mean error vs the realised max at k=10, R=10 is 0.793 (arXiv v4, App. I.3; v3 printed 0.794)
    assert np.mean(fc - realized_max) == pytest.approx(0.793, abs=0.06)
    # vs the quantile Q(N) = log N it is larger by about Euler's gamma
    assert np.mean(fc - math.log(N)) == pytest.approx(1.37, abs=0.06)
    assert np.mean(fc < math.log(N)) == pytest.approx(0.31, abs=0.02)


def test_s8_inverse_ge_forward():
    m, k = 500, 10
    tops = _exp_tops(2000, m, k, seed=4)
    logS = weibull_logpos(k, m)
    for N in (1e4, 5e4):
        for t in tops:
            inv = e1_unweighted(t, m, k, [N])[N][0]
            fwd = forward_ols_forecast(t, logS, N)
            assert inv >= fwd - 1e-9


def test_line_recovers_exact_exponential():
    # points exactly on log S = -s  ->  forecast is exactly log N
    k, m = 10, 500
    logS = weibull_logpos(k, m)
    x = -logS
    a, b = inverse_ols(x, logS)
    assert a == pytest.approx(-1.0)
    assert e1_unweighted(x, m, k, [1e4])[1e4][0] == pytest.approx(math.log(1e4))
