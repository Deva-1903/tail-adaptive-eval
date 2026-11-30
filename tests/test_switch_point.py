"""Switch point = lowest recall from which every higher-recall setting wins."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

path = Path(__file__).resolve().parents[1] / "scripts" / "switch_point.py"
spec = importlib.util.spec_from_file_location("switch_point", path)
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


def _g(wins):
    return pd.DataFrame({"recall_K": [0.0, 0.3, 0.6, 1.0], "win": wins})


def test_switch_point_cases():
    assert sp.switch(_g([True, False, True, True]), "win") == (0.3, 0.6)   # loss below, wins above
    last, first = sp.switch(_g([True, True, True, True]), "win")           # never loses
    assert np.isnan(last) and first == 0.0
    last, first = sp.switch(_g([True, True, True, False]), "win")          # top setting loses
    assert last == 1.0 and np.isnan(first)
