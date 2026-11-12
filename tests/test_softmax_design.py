import numpy as np
import pytest

from tailsim.designs import SoftmaxDesign, draw_softmax, softmax_q
from tailsim.distributions import MixtureSpec
from tailsim.estimators import e3_selfnorm, e3_weighted_quantile, weighted_sample
from tailsim.pool import make_pool
from tailsim.proxy import ProxySpec


def _pool(seed=0, n=20000):
    return make_pool(np.random.default_rng(seed), MixtureSpec(eps=1e-3), ProxySpec(3.0, 1.0), n)


@pytest.mark.parametrize("alpha,T", [(0.0, 1.0), (0.2, 1.0), (0.5, 2.0), (1.0, 1.0)])
def test_softmax_q_sums_to_one_and_weights_are_inverse(alpha, T):
    pool = _pool()
    d = SoftmaxDesign("s", alpha=alpha, T=T)
    q = softmax_q(pool, d)
    assert q.sum() == pytest.approx(1.0)
    assert (q >= alpha / pool.n - 1e-15).all()
    dr = draw_softmax(pool, d, np.random.default_rng(1).random(300))
    np.testing.assert_allclose(dr.q, q[dr.idx])
    np.testing.assert_allclose(dr.w, 1.0 / (pool.n * q[dr.idx]))
    if alpha > 0:
        assert dr.w.max() <= 1.0 / alpha + 1e-9


def test_selfnorm_equals_e3_for_unit_weights():
    rng = np.random.default_rng(3)
    y = rng.exponential(1.0, 1000)
    idx = rng.integers(0, 1000, 500)
    ws = weighted_sample(idx, y, np.ones(500))
    Ns = (100.0, 1000.0)
    assert e3_selfnorm(ws, Ns) == e3_weighted_quantile(ws, Ns)
