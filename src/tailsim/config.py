"""Experiment configs (YAML) -> list of cells. A cell = one setting of the data-generating process;
all designs, estimators, and targets N are evaluated inside every trial of a cell (paired)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import yaml

from .designs import Design
from .distributions import MixtureSpec
from .proxy import ProxySpec


@dataclass
class Cell:
    cell_id: int
    mix: MixtureSpec
    proxy: ProxySpec
    n: int
    m: int
    k: int
    Ns: tuple
    designs: tuple
    min_secant_ratio: float
    max_extrap_ratio: float
    recall_K: int
    Q: dict = field(default_factory=dict)

    def describe(self) -> dict:
        return dict(cell_id=self.cell_id, mixture=self.mix.label or f"{self.mix.bulk}+N({self.mix.rare_mu},{self.mix.rare_sigma})",
                    bulk=self.mix.bulk, rare_mu=self.mix.rare_mu, rare_sigma=self.mix.rare_sigma,
                    eps=self.mix.eps, sigma_z=self.proxy.sigma, detect=self.proxy.detect,
                    n=self.n, m=self.m, k=self.k)


def load_config(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def n_chunks(cfg: dict) -> int:
    T = int(cfg["trials_per_cell"])
    return -(-T // int(cfg.get("chunk_size", T)))


def chunk_name(cell_id: int, chunk: int) -> str:
    return f"cell{cell_id:03d}_chunk{chunk:02d}.parquet"


def expand_cells(cfg: dict) -> list[Cell]:
    grid = cfg["grid"]
    mixtures = grid["mixture"]
    eps_list = grid["eps"]
    proxies = grid["proxy"]
    m_list = grid.get("m", [cfg["m"]])
    k_list = grid.get("k", [cfg["k"]])
    designs = tuple(Design(**d) for d in cfg["designs"])
    Ns = tuple(float(N) for N in cfg["Ns"])
    cells = []
    for cid, (mx, eps, px, m, k) in enumerate(itertools.product(mixtures, eps_list, proxies, m_list, k_list)):
        mix = MixtureSpec(eps=float(eps), **mx)
        cell = Cell(cell_id=cid, mix=mix, proxy=ProxySpec(**px), n=int(cfg["n"]), m=int(m), k=int(k),
                    Ns=Ns, designs=designs, min_secant_ratio=float(cfg.get("e2_min_secant_ratio", 0.2)),
                    max_extrap_ratio=float(cfg.get("e2_max_extrap_ratio", 5.0)),
                    recall_K=int(cfg.get("recall_K", 500)))
        cell.Q = {N: mix.quantile_N(N) for N in Ns}
        cells.append(cell)
    return cells
