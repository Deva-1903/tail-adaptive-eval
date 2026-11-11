"""tailsim: proxy-guided, importance-weighted evaluation for one-in-N tail-risk forecasting."""
from .config import Cell, expand_cells, load_config
from .designs import Design, draw
from .distributions import MixtureSpec
from .estimators import e1_unweighted, e2_raw, e2_unstable, e3_weighted_quantile, weighted_sample
from .pool import Pool, make_pool, pool_quantile
from .proxy import ProxySpec
from .trial import run_trial

__all__ = ["Cell", "Design", "MixtureSpec", "Pool", "ProxySpec", "draw", "e1_unweighted",
           "e2_raw", "e2_unstable", "e3_weighted_quantile", "expand_cells", "load_config", "make_pool",
           "pool_quantile", "run_trial", "weighted_sample"]
__version__ = "0.1.0"
