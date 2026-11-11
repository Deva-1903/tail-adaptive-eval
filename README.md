# When Does Adaptive Evaluation Improve Extreme-Tail Safety Forecasting?

CS 690S (AI Alignment, Fall 2026), Deva Anand & Kaushik Parthasarathy.

Before deployment you can afford only `m = 500` expensive ("gold") evaluations from a pool of `n = 100,000`
tasks, but you want the **one-in-N risk quantile** `Q(N) = F^{-1}(1 - 1/N)`. A rare high-risk mode
(prevalence `eps = 2e-4`) is missed by uniform evaluation about 90% of the time, so the standard
extrapolator (Jones et al. 2025; Schwarzer & Niekum 2026) badly **under-predicts**. We study whether
proxy-guided, importance-weighted evaluation fixes this, and when it backfires.

* `plan/project_plan.pdf`: the detailed plan, proposal revisions, and theory guide
* `plan/project_explained_simply.pdf`: a plain-language explainer
* `690s_Project.pdf`: the proposal
* `plan/project_review.txt`: an independent review of the plan; its code-level points are implemented
  here (draw-level E2 that nests E1 exactly, unit-free guard, explicit failure policies, Holm-corrected
  primary family, stale-run protection)

## What is implemented

| Piece | File |
|---|---|
| Mixture `F = (1-eps)F0 + eps F1`, exact `Q(N)` by root-finding | `src/tailsim/distributions.py` |
| Pool (gold `y`, proxy `z`, rare flags), pool quantile `Q_U(N)` | `src/tailsim/pool.py` |
| Proxy model (noise `sigma_z`, rare-detection rate), recall@K, AUROC | `src/tailsim/proxy.py` |
| Designs `q_t = alpha/n + (1-alpha) g_t`: uniform, top-K, rank-exp, batch-adaptive (`g ∝ sqrt(pi_hat(z))`) | `src/tailsim/designs.py` |
| Estimators: **E1** unweighted inverse-OLS (published baseline; declared fallback if the fit is degenerate) · **E2raw** importance-weighted inverse-OLS (draw-level; *equals E1 exactly* with unit weights) · **E2** guarded hybrid: E2raw, or E3 when the fit is unstable (unit-free secant + over-extrapolation tests) · **E3** weighted empirical quantile | `src/tailsim/estimators.py` |
| Paired trial: one pool, common random numbers, all designs × estimators × N | `src/tailsim/trial.py` |
| Paired bootstrap (CIs + one-sided p-values), intersection-union H1 test, Holm correction | `src/tailsim/metrics.py` |

Sanity checks from the plan are unit tests (`pytest`, a few seconds):
S1 exact `Q(N)` vs Monte Carlo · S2 reproduces Schwarzer & Niekum's rank-term bias (0.794 at k=10, R=10) ·
S3 E2raw equals E1 with unit weights, repeats included, and the guard never fires for uniform sampling · S4 weighted survival is unbiased (static and adaptive designs) ·
S5 weights are bounded by `1/alpha` · S6 for fixed (non-adaptive) designs, discovery probability equals `1 - (1 - q(R))^m` · S8 inverse-OLS ≥ forward-OLS.

## Quickstart (laptop)

```bash
pip install -e ".[dev]"
pytest                                                    # sanity checks
python experiments/run_cell.py --config experiments/configs/pilot.yaml --all --out-dir results/raw/pilot
python scripts/aggregate.py results/raw/pilot --out-dir results/summary/pilot --config experiments/configs/pilot.yaml
python scripts/plots.py results/summary/pilot --out figures/pilot
```

## Running the big sweeps on Unity

Configs: `main.yaml` (72 cells × 2000 trials), `ablate.yaml` (k, m, K, adaptive), `pilot.yaml`.

```bash
# laptop: push code (rsync over the `unity` ssh host)
bash scripts/sync_unity.sh push
# Unity (login node), from ~/tail-adaptive-eval
bash slurm/setup_unity.sh                          # once: python/3.12.3 venv in ~/venvs/tailsim
bash slurm/submit.sh experiments/configs/main.yaml # job array + dependent aggregation job
squeue -u $USER
# laptop: pull summaries + figures when done
bash scripts/sync_unity.sh pull
```

Each array task is one (cell, chunk of 500 trials) and takes about 30 s on one core. Tasks are
resume-safe (existing outputs are skipped; writes are atomic), so preemptible partitions are fine.
Every output records a hash of the simulation config; re-running after changing a config stops with an
error instead of silently mixing stale results.
Raw per-trial parquet stays on Unity (`results/raw/`, git-ignored). Summaries (`results/summary/`)
and figures (`figures/`) are small and committed.

## Outputs

* `results/summary/<config>/summary.csv`: per cell × design × estimator × N: RMSE, bias, SD,
  median/90th-pct |error|, P(under), mean shortfall, RMSE vs `Q_U`, discovery, ESS, E2 guard rate,
  E3 resolved rate, proxy recall/AUROC.
* `results/summary/<config>/comparisons.csv`: paired bootstrap vs uniform+E1 (ΔRMSE, Δunder,
  Δshortfall with 95% CIs and one-sided p-values), exploratory and unadjusted.
* `results/summary/<config>/primary.csv`: the confirmatory H1 family declared in the config's
  `primary:` block (proposed; freeze it before the final run), with Holm-adjusted p-values.
* `results/summary/<config>/completeness.csv`: trials found per cell.
* `figures/<config>/`: RMSE / under-prediction / discovery vs alpha, and the crossover plot vs proxy recall.
