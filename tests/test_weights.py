"""S3 nesting, S4 IS unbiasedness (static + adaptive), S5 weight bound, S6 discovery formula."""
import numpy as np
import pytest

from tailsim.designs import Design, draw, mix, proxy_part
from tailsim.distributions import MixtureSpec
from tailsim.estimators import e1_unweighted, e2_raw, e2_unstable, e3_weighted_quantile, weighted_sample
from tailsim.pool import make_pool
from tailsim.proxy import ProxySpec


@pytest.fixture(scope="module")
def small_pool():
    rng = np.random.default_rng(10)
    return make_pool(rng, MixtureSpec(eps=5e-3, rare_mu=12), ProxySpec(sigma=1.0, detect=1.0), 4000)


def test_s3_nesting_uniform(small_pool):
    """With unit weights, unguarded E2 equals E1 exactly, repeated draws included."""
    rng = np.random.default_rng(11)
    for _ in range(50):
        dr = draw(small_pool, Design("u", "uniform"), rng.random(200))
        assert np.allclose(dr.w, 1.0)
        yd = small_pool.y[dr.idx]
        e1 = e1_unweighted(yd, 200, 10, [1e3])[1e3][0]
        e2, _ = e2_raw(yd, dr.w, 200, 10, [1e3])
        assert e2[1e3] == pytest.approx(e1, rel=1e-12, abs=1e-12)


def test_s3_nesting_with_duplicates():
    # counterexample from the plan review: draws [10,10,9,8,7], m=5, k=3, N=100 -> E1 = 14.20189056
    yd = np.array([10.0, 10.0, 9.0, 8.0, 7.0])
    e1 = e1_unweighted(yd, 5, 3, [100.0])[100.0][0]
    e2, _ = e2_raw(yd, np.ones(5), 5, 3, [100.0])
    assert e1 == pytest.approx(14.20189056, abs=1e-7)
    assert e2[100.0] == pytest.approx(e1, abs=1e-12)


def test_e1_degenerate_policy():
    yd = np.array([5.0] * 12 + [1.0] * 20)  # top-10 draws identical -> no spread
    out = e1_unweighted(yd, 32, 10, [1e3])[1e3]
    assert out == (5.0, True)


@pytest.mark.parametrize("k", [5, 10, 20])
def test_zero_spread_is_detected_for_arbitrary_scores(k):
    """Regression test: k copies of a score like 16.83 do not average back to exactly 16.83, so the
    spread must be tested on the scores, not on sxx. Every such fit has to take the declared fallbacks."""
    rng = np.random.default_rng(17)
    for v in rng.normal(16.0, 1.0, size=500):
        yd = np.concatenate([np.full(k, v), rng.uniform(0.0, 5.0, size=100 - k)])  # one item drawn k times on top
        w = np.concatenate([np.full(k, 0.02), np.ones(100 - k)])
        assert e1_unweighted(yd, 100, k, [1e3])[1e3] == (v, True)        # E1: sample maximum, flagged
        e2, info = e2_raw(yd, w, 100, k, [1e3])
        assert np.isnan(e2[1e3]) and np.isnan(info["a"])                 # raw E2: undefined, never a made-up number
        assert e2_unstable(info, 0.2, 1e3, 5.0)                          # guarded E2: falls back to E3


def test_e2_guard_is_unit_free(small_pool):
    rng = np.random.default_rng(15)
    d = Design("t", "topk", alpha=0.2, K=50)
    for _ in range(30):
        dr = draw(small_pool, d, rng.random(100))
        yd = small_pool.y[dr.idx]
        _, i1 = e2_raw(yd, dr.w, 100, 10, [1e3])
        _, i2 = e2_raw(37.0 * yd + 5.0, dr.w, 100, 10, [1e3])  # affine change of score units
        assert e2_unstable(i1, 0.2) == e2_unstable(i2, 0.2)
        if np.isfinite(i1["secant_ratio"]):
            assert i1["secant_ratio"] == pytest.approx(i2["secant_ratio"], rel=1e-9)
        assert not (np.isfinite(i1["a"]) and i1["a"] > 0)  # positive weights -> slope never positive


def _survival_estimates(pool, design, m, reps, thresholds, seed):
    rng = np.random.default_rng(seed)
    est = np.zeros((reps, len(thresholds)))
    for r in range(reps):
        dr = draw(pool, design, rng.random(m))
        w, Y = dr.w, pool.y[dr.idx]
        est[r] = [(w * (Y > s)).sum() / m for s in thresholds]
    return est


@pytest.mark.parametrize("design", [Design("topk", "topk", alpha=0.2, K=50),
                                    Design("rexp", "rankexp", alpha=0.5, K=50),
                                    Design("adapt", "adaptive", alpha=0.2, K=50, batches=5, tau_level=0.02)])
def test_s4_unbiased_survival(small_pool, design):
    thresholds = np.quantile(small_pool.y, [0.9, 0.99, 0.997])
    reps = 3000 if design.family != "adaptive" else 1500
    est = _survival_estimates(small_pool, design, 100, reps, thresholds, seed=12)
    truth = np.array([(small_pool.y > s).mean() for s in thresholds])
    se = est.std(axis=0, ddof=1) / np.sqrt(reps)
    assert np.all(np.abs(est.mean(axis=0) - truth) < 4.5 * se + 1e-12)


@pytest.mark.parametrize("alpha", [0.2, 0.5, 1.0])
@pytest.mark.parametrize("family", ["topk", "rankexp", "adaptive"])
def test_s5_weight_bound(small_pool, family, alpha):
    rng = np.random.default_rng(13)
    for _ in range(20):
        dr = draw(small_pool, Design("d", family, alpha=alpha, K=50, batches=4, tau_level=0.02), rng.random(100))
        assert dr.w.max() <= 1.0 / alpha + 1e-9


def test_s6_discovery_formula(small_pool):
    d = Design("topk", "topk", alpha=0.2, K=50)
    q = mix(proxy_part(small_pool, d.family, d.K), d.alpha)
    qR = q[small_pool.rare].sum()
    m, reps = 30, 4000
    rng = np.random.default_rng(14)
    hits = np.mean([small_pool.rare[draw(small_pool, d, rng.random(m)).idx].any() for _ in range(reps)])
    theory = 1 - (1 - qR) ** m
    assert hits == pytest.approx(theory, abs=4 * np.sqrt(theory * (1 - theory) / reps) + 1e-3)


def test_e3_resolution_logic():
    # uniform weights: smallest representable survival is 1/m -> 1/N below it is unresolved
    idx = np.arange(10)
    y = np.linspace(10, 1, 10)
    ws = weighted_sample(idx, y, np.ones(10))
    out = e3_weighted_quantile(ws, [5.0, 100.0])
    assert out[5.0] == (y[2], True)      # 2/10 <= 1/5 -> third largest
    assert out[100.0] == (y[0], False)   # cannot resolve 1/100 with 10 unit-weight draws


def test_guard_never_fires_for_uniform_main_setting():
    """At m=500, k=10, N in {1e4, 5e4}, uniform sampling must keep E2 == E1 (guard silent)."""
    from tailsim.estimators import extrap_ratio
    rng = np.random.default_rng(16)
    for _ in range(200):
        yd = rng.exponential(size=500)
        e1 = e1_unweighted(yd, 500, 10, [1e4, 5e4])
        e2, info = e2_raw(yd, np.ones(500), 500, 10, [1e4, 5e4])
        for N in (1e4, 5e4):
            assert not e2_unstable(info, 0.2, N, 5.0)
            assert e2[N] == pytest.approx(e1[N][0], abs=1e-12)
            assert extrap_ratio(info, N) == pytest.approx(np.log(N / 501) / np.log(10), abs=1e-9)
