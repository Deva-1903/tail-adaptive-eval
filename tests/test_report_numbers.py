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
