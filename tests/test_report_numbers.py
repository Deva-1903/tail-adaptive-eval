"""The report's headline numbers come out of the committed main summary unchanged."""
import pandas as pd

HEADLINE = {  # (design, estimator, N): RMSE in the headline cell (sep, eps 2e-4, sigma_z 3, proxy sees all)
    ("uniform", "E1", 10000.0): 7.62,
    ("topk_a0.2", "E2", 10000.0): 1.53,
    ("topk_a0.2", "E2", 50000.0): 0.93,
}


def test_headline_rmse_matches_summary():
    s = pd.read_csv("results/summary/main/summary.csv")
    s = s[(s.mixture == "sep") & (s.eps == 2e-4) & (s.sigma_z == 3.0) & (s.detect == 1.0)]
    s = s.set_index(["design", "estimator", "N"]).rmse
    for key, rmse in HEADLINE.items():
        assert round(s.loc[key], 2) == rmse, key


def test_report_runs_reproduce_main():
    """The softmax sweep and the recall-adjusted runs reuse the main run's pools: their reference rows must match."""
    s = pd.read_csv("results/summary/main/summary.csv")
    s = s[(s.mixture == "sep") & (s.eps == 2e-4)]
    key = ["sigma_z", "detect", "N"]
    main = s[(s.design == "topk_a0.2") & (s.estimator == "E2")].set_index(key).under
    r = pd.read_csv("results/summary/recall_adjusted.csv")
    r = r[(r.r0 == 1.0) & (r.estimator == "E2")].set_index(key).under
    assert (r - main.loc[r.index]).abs().max() < 1e-12
    sw = pd.read_csv("results/summary/softmax_sweep/summary.csv")
    sw = sw[(sw.method == "uniform") & (sw.estimator == "E1")].set_index(["detect", "N"]).rmse
    base = s[(s.design == "uniform") & (s.estimator == "E1") & (s.sigma_z == 3.0)].set_index(["detect", "N"]).rmse
    assert (sw - base.loc[sw.index]).abs().max() < 1e-9
