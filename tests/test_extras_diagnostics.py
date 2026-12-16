"""Fallback metadata must survive the additions runner, not just estimator calls."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_extras_records_repeated_maximum_fallback_and_resolution():
    path = Path(__file__).resolve().parents[1] / "midpoint_checkin" / "additions" / "run_extras.py"
    spec = importlib.util.spec_from_file_location("run_extras", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # One high-scoring task appears ten times: both line fits lack spread.
    y_pool = np.concatenate([[16.0], np.linspace(9.0, 0.0, 490)])
    idx = np.concatenate([np.zeros(10, dtype=int), np.arange(1, 491)])
    cell = SimpleNamespace(k=10, Ns=(1e4, 5e4), Q={1e4: 16.0, 5e4: 17.0},
                           min_secant_ratio=0.2, max_extrap_ratio=5.0)
    base = dict(trial=0, _rare=np.zeros(len(y_pool), dtype=bool))
    rows = module.evaluate(cell, "concentrated", idx, np.ones(500), y_pool, 500, base)
    assert len(rows) == 8
    for N in cell.Ns:
        by_estimator = {r["estimator"]: r for r in rows if r["N"] == N}
        assert by_estimator["E1"]["degenerate"] is True
        assert by_estimator["E1"]["guard"] is False
        assert by_estimator["E2"]["guard"] is True
        assert by_estimator["E2"]["resolved"] is False
        for name in ("E3", "E3sn"):
            assert by_estimator[name]["resolved"] is False
            assert by_estimator[name]["degenerate"] is False
        # The diagnostics do not change either fallback's numerical result.
        assert all(row["Qhat"] == 16.0 for row in by_estimator.values())
    assert all("_rare" not in row for row in rows)
    spread = module.evaluate(cell, "spread", np.arange(500), np.ones(500),
                             np.linspace(16.0, 0.0, 500), 500,
                             dict(trial=1, _rare=np.zeros(500, dtype=bool)))
    assert all(not r["degenerate"] for r in spread if r["estimator"] == "E1")
    assert all(not r["guard"] for r in spread if r["estimator"] == "E2")
