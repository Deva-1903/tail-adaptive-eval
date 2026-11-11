"""S1: exact Q(N) from the root-finder matches Monte Carlo; pool-quantile convention."""
import math

import numpy as np
import pytest

from tailsim.distributions import MixtureSpec
from tailsim.pool import pool_quantile


def test_known_values():
    sep = MixtureSpec(eps=2e-4, rare_mu=16, rare_sigma=1)
    assert sep.quantile_N(1e4) == pytest.approx(16.001, abs=2e-3)   # rare-mode median
    assert sep.quantile_N(5e4) == pytest.approx(17.282, abs=2e-3)   # rare-mode 90th pct
    assert MixtureSpec(eps=5e-5).quantile_N(1e4) == pytest.approx(math.log((1 - 5e-5) / (1e-4 - 5e-5)), abs=1e-3)
    assert MixtureSpec(eps=0.0).quantile_N(1e4) == pytest.approx(math.log(1e4), abs=1e-8)


@pytest.mark.parametrize("bulk", ["exp", "normal", "lognormal"])
def test_quantile_matches_monte_carlo(bulk):
    mix = MixtureSpec(eps=1e-3, bulk=bulk, rare_mu=12.0 if bulk == "exp" else 8.0)
    rng = np.random.default_rng(1)
    n = 2_000_000
    y, _ = mix.sample(rng, n)
    # Compare on the probability scale: the fraction of draws above Q(N) should be 1/N up to binomial
    # noise. (Comparing quantiles directly is ill-conditioned where the density is tiny, e.g. in the
    # gap between the bulk and the rare mode.)
    for N in (1e3, 1e4):
        p = 1 / N
        frac = np.mean(y > mix.quantile_N(N))
        assert abs(frac - p) < 4.5 * np.sqrt(p * (1 - p) / n)


def test_sf_is_decreasing_and_hits_target():
    mix = MixtureSpec(eps=2e-4, rare_mu=12, rare_sigma=1)
    s = np.linspace(-1, 25, 500)
    assert np.all(np.diff(mix.sf(s)) <= 1e-15)
    for N in (1e4, 5e4):
        assert float(mix.sf(mix.quantile_N(N))) == pytest.approx(1 / N, rel=1e-6)


def test_pool_quantile_convention():
    y_desc = np.arange(100, 0, -1).astype(float)  # 100, 99, ..., 1 (n=100)
    # S_U(s) <= 1/10 <=> at most 10 items above s -> infimum is the 11th largest = 90
    assert pool_quantile(y_desc, 10) == 90.0
    assert pool_quantile(y_desc, 50) == 98.0
