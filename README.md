# When Does Adaptive Evaluation Improve Extreme-Tail Safety Forecasting?

CS 690S (AI Alignment, Fall 2026) final project · Deva Anand and Kaushik Parthasarathy

New here? Read [`plan/project_explained_simply.pdf`](plan/project_explained_simply.pdf) first. It explains the
whole project with no background assumed. This README is the short version plus how to run the code.

## The project in one minute

Before an AI system is released, it is tested on a few hundred examples. After release it handles millions of
requests. Suppose a rare kind of request (say 2 in every 10,000) makes it behave dangerously. A random test
set of 500 will usually contain none of them, so any forecast built from that test set says the system is
safer than it is.

We ask whether **choosing which examples to test** fixes this. A cheap, imperfect "proxy" score is available
for every example. We spend most of the test budget on the examples the proxy finds suspicious, keep part of
the budget random as insurance, and then correct for having picked on purpose by weighting each result
(importance sampling). In a simulator where the true answer is known, we measure when this gives a better
forecast of the worst-case risk and when it backfires.

What we found (main grid, confirmed on a fresh seed; H1 frozen as declared before the run):

- **A proxy that can see the rare kind helps a lot.** Forecast error drops by a factor of about 5 to 10, and
  forecasts are too low less often.
- **A proxy that is blind to the rare kind makes things worse where it matters.** Top-K forecasts with weights are
  too low in 98.6–99.7% of trials (92.5–99.7% over all weighted designs), against 79–86% for random testing.
  Nothing the evaluator can see in its own run warns about this.
- **Finding the rare kind is not enough.** A proxy that sees half of the rare examples still finds at least
  one in 99.7% of trials, yet the forecast for one of our two targets is too low 92% of the time.

## The problem, with numbers

| Symbol | Meaning | Main setting |
|---|---|---|
| `n` | size of the pool of candidate tasks | 100,000 |
| `m` | "gold" evaluations we can afford (expensive, accurate) | 500 |
| `N` | deployment scale we forecast for | 10,000 and 50,000 |
| `Q(N)` | the **one-in-N risk level**: the score that only 1 task in N exceeds | 16.00 and 17.28 |
| `eps` | share of tasks that belong to the rare high-risk kind | 2 in 10,000 |
| proxy | cheap, noisy score known for every task in the pool | noise `sigma_z`, detection rate |
| `alpha` | share of the budget spent on purely random tasks | 0, 0.2, 0.5, or 1 |
| `K` | how many top-ranked tasks the proxy-guided part concentrates on | 500 |

Ordinary tasks have scores from an Exp(1) distribution, almost always below 11. The rare kind has scores
around 16. The rare kind is 2 in 10,000 and we want the 1-in-10,000 level, so **the answer is set entirely by
the rare kind**.

Random testing misses the rare kind with probability `(1 - eps)^m = 0.905`. The standard forecaster
(Jones et al. 2025, analysed by Schwarzer & Niekum 2026) fits a straight line to the 10 highest test scores on
a log-rarity scale and extends it out to 1-in-N. When the rare kind is missing from the sample, the line only
describes ordinary tasks, and the forecast lands around 10 to 11 instead of 16.

## The idea

1. **Rank** every task in the pool with the cheap proxy.
2. **Sample** the 500 tasks to evaluate from `q = alpha × uniform + (1 − alpha) × proxy-guided`. The
   proxy-guided part is either uniform over the proxy's top `K` tasks ("top-K") or decays exponentially with
   proxy rank ("rank-exp").
3. **Record** each draw's probability `q` and give its result the weight `w = (1/n) / q`. Over-sampled tasks
   count for less, so the weighted sample still represents the whole pool. Since `q ≥ alpha/n`, no weight
   exceeds `1/alpha`.
4. **Forecast** `Q(N)` from the weighted results.

We compare three forecasters:

| | What it does | Role |
|---|---|---|
| **E1** | The published method: a line through the top 10 scores, ignoring how they were sampled | Baseline under random testing; the "naive" mistake under proxy-guided testing |
| **E2** | The same line, but each point's rarity comes from the weights. Identical to E1 when every weight is 1. Falls back to E3 when the fit is unstable | Our extension |
| **E3** | No line: read the 1-in-N level straight off the weighted sample | Simple alternative |

## Results so far

Main setting: rare kind far above ordinary scores ("separated"), `eps = 2e-4`, proxy noise `sigma_z = 3`,
`m = 500`, 2,000 paired trials. Each entry is the typical forecast error (RMSE). The percentage in parentheses
is how often the forecast was **too low**, which is the dangerous direction.

| Design + forecaster | Proxy sees all rare tasks, N = 10,000 | N = 50,000 | Sees half, N = 10,000 | N = 50,000 | Blind, N = 10,000 | N = 50,000 |
|---|---|---|---|---|---|---|
| Random testing + E1 (baseline) | 7.62 (86%) | 9.36 (81%) | 7.62 (86%) | 9.43 (79%) | 7.55 (86%) | 9.27 (80%) |
| Proxy only, no weights (`alpha = 0`) + E1 | 6.04 (0%) | 7.03 (0%) | 13.56 (0%) | 17.81 (0%) | 4.71 (50%) | 6.49 (41%) |
| Top-K, `alpha = 0.2` + **E2** | **1.53** (55%) | 0.93 (28%) | 4.40 (92%) | 1.71 (29%) | 7.42 (99%) | 6.26 (100%) |
| Top-K, `alpha = 0.2` + **E3** | 1.77 (60%) | **0.65** (57%) | 4.81 (94%) | 1.37 (78%) | 7.47 (99%) | 6.72 (99%) |

How often the rare kind was found at least once (random testing / top-K): 9% / 100% when the proxy sees all
rare tasks, 10% / 99.7% when it sees half, 9% / 7% when it is blind.

![RMSE ratio and change in under-prediction against proxy recall](checkin/fig_tradeoff.png)

*Top-K (`alpha = 0.2`) + E2 compared with random testing + E1, for all 12 proxy settings. The x-axis is the
fraction of rare tasks that the proxy places in its top 500 ("recall@500").*

Where each hypothesis stands:

| | Hypothesis | Status |
|---|---|---|
| H0 | Proxy-guided sampling finds the rare kind more often | A sanity check. Discovery matches the formula `1 − (1 − q(R))^m` |
| H1 | Informative proxy: lower RMSE without more under-prediction | **Supported in the main cell.** RMSE is lower by 5.6–8.4, the too-low rate by 23–73 points, mean shortfall by 3.6–4.3. All four comparisons declared before the run pass after Holm correction (p = 0.002), and pass again on a fresh seed |
| H2 | Blind proxy: the advantage disappears or reverses | **Supported for under-prediction** (top-K, `alpha = 0.2`: 98.6–99.7% too low, against 79–86%). **Mixed for RMSE**: 0.86–1.20× random testing at N = 10,000 but 0.60–0.85× at 50,000 |
| H3 | There is a crossover in proxy quality | RMSE gains start at recall of about 0.3–0.5 for N = 10,000 and at almost any recall for 50,000. The too-low rate at N = 10,000 improves only once recall reaches about 0.6 |
| H4 | A larger random share `alpha` buys robustness | **Not supported.** Going from 0.2 to 0.5 costs accuracy where the proxy is good and does not improve the worst case. The batch-adaptive design is dropped from scope |

Other things worth knowing before reading the numbers:

- **Why RMSE is "mixed" with a blind proxy.** Random testing finds the rare kind in about 9% of trials, and
  in those trials E1 overshoots by 16 to 24 on average. Those few trials account for roughly half to
  two-thirds of its squared error. A method can beat that RMSE and still be too low almost every time, so we
  report both.
- **"Too low about 60% of the time" is not a failure by itself.** Even the full-pool benchmark, which uses
  all 100,000 gold scores, falls below `Q(N)` in about 58% of trials at N = 10,000 and 68% at 50,000. That
  is a property of an empirical quantile from a finite pool.
- **Weighting can raise the too-low rate where random testing was not failing**, for example when `Q(N)`
  lies among ordinary scores (`eps = 5e-5`, N = 10,000: 42% to 62%) even though RMSE falls (4.68 to 1.91).
- **Proxy-only sampling without weights over-predicts badly** (RMSE up to 32). With a blind proxy that
  partly cancels the missed rare kind, which is a trap when judging by RMSE alone.
- **The E2 guard matters.** Without it, uneven weights occasionally produce absurd lines. The guard fires in
  at most 0.3% of trials when the proxy is good (`sigma_z ≤ 3`, full detection) and in up to 22% of trials
  with a blind proxy at `eps = 1e-3`.
- **Ablations** ([`figures/ablate/ablation_tables.md`](figures/ablate/ablation_tables.md)): a larger budget
  helps the weighted methods most (E2 RMSE 0.58 against 7.60 for the baseline at `m = 1000`); `K = 100` suits
  sharp proxies and `K = 2000` over-predicts; the batch-adaptive design currently does worse than the fixed
  designs (E2 RMSE 4.91 against 0.87 at N = 50,000). With `K = 100` and a large budget the same few tasks
  are drawn again and again, so the top `k` draws are often one task and no line can be fitted (up to 91%
  of trials at `m = 1000`, `k = 5`). In those cells the guard fires every time and "E2" is simply E3.
- **Budget fairness is an open question.** Top-K at `alpha = 0.2` redraws tasks, so it grades about 375
  distinct tasks against 499 for random testing.

## Final runs (30 Nov)

Run on the COOK cluster with the same code as the 12 Nov runs. Configs in `experiments/configs/`, summaries in
`results/summary/<config>/`.

**Fresh-seed confirmation (`confirm.yaml`, seed 6901, main used 6900).** The H1 family is frozen exactly as
declared before the main run. All four comparisons pass again (Holm p = 0.002). Across every cell and main
method, RMSE on the new seed over RMSE on the old one has median 1.00 and 90% of values within 0.95–1.05.
Too-low rates moved by 0.005 (median), 0.045 at most.

**Other ordinary-score shapes (`robust_normal.yaml`, `robust_lognormal.yaml`).** The rare mode sits where the
bulk's tail probability matches the exp setup, and `sigma_z` is recalibrated per bulk to give the same
recall@500. Headline cell, best-but-one proxy, RMSE / too-low rate:

| Bulk | N | Random + E1 | Top-K 0.2 + E2 | Top-K 0.2 + E3 | Blind proxy + E2, too low |
|---|---|---|---|---|---|
| exp | 10,000 | 7.62 / 0.86 | 1.53 / 0.55 | 1.77 / 0.60 | 0.99 |
| normal | 10,000 | 1.70 / 0.76 | 0.56 / 0.54 | 0.62 / 0.60 | 0.99 |
| lognormal | 10,000 | 153 / 0.91 | 39.4 / 0.57 | 40.6 / 0.63 | 0.99 |

Same pattern in all three. RMSE is in score units, so compare ratios to random testing, not raw values
([`figures/report/robustness.png`](figures/report/robustness.png)).

**Switch points (`scripts/switch_point.py`).** The lowest tested recall from which every better proxy also
wins. In the headline cell the full H1 test switches at recall 0.63 (N = 10,000) and 0.16 (N = 50,000) with
the exp bulk; 0.61–0.63 and 0.16–0.28 across the three bulks. Where random testing already does fine on the too-low rate
(`eps = 1e-3`, or `Q(N)` among ordinary scores) there is no switch. All 43 settings with recall above 0.3 that
fail the test fail on the too-low margin; only one also fails on RMSE. These are intervals between tested settings.

**The lognormal cliff.** With a lognormal bulk, top-K + E2 is either close (87% of trials within 5) or lands
in the bulk, about 117 below the rare mode. The 1-in-10,000 level is the middle of the roughly 20 rare tasks,
so the forecaster has to see about half of them; it lands in the bulk in 94% of trials that see 3 and in none
that see 10 or more ([`figures/report/lognormal_cliff.png`](figures/report/lognormal_cliff.png)). The same
mechanism exists with the exp bulk, where the gap is only about 6. The E2 guard never fires on these trials.

**Can the evaluator tell the proxy is blind? (`scripts/blind_check.py`)** No. With a fixed design the weights
do not depend on proxy quality (effective sample size about 100, max weight 5, about 375 distinct tasks in
every cell). The guard fires in 0.4–10% of blind runs against 0–2.5% otherwise, one bit per run. Per-trial
signals (gap between E1 and E2, gap between E2 and E3, fit statistics) separate blind from informative with
AUROC 0.51–0.65. Only the forecast itself separates them, and judging that needs the answer. A blind proxy's
sample looks like a world with no rare kind; only the uniform part can contradict it, with chance at most
`1 − (1 − eps)^(alpha·m)`: 2% at `eps = 2e-4`, 9.5% at `1e-3`.

Everything is synthetic.

**Where the numbers come from.** Every committed summary and figure is the output of one Unity run on
12 Nov 2026 with code version `18a3c8f`; the 30 Nov COOK runs above use the same simulator code. That run repeated the first one (code `0d3732e`, same seeds) after a
fix to how a line fit with no spread is detected. The main grid agrees with the first run to floating-point
rounding and the H1 test is identical. In the ablation, the only rows that changed are E1 and unguarded E2 on
proxy-guided designs, which is where the fix applies; none of the numbers quoted above moved.

## Which document to read

| Document | What it is | Read it for |
|---|---|---|
| [`plan/project_explained_simply.pdf`](plan/project_explained_simply.pdf) | 18-page plain-language explainer, written for a first-year student | The problem, the idea and every concept, from scratch |
| [`690s_Project.pdf`](690s_Project.pdf) | The one-page proposal | What we promised and the original hypotheses |
| [`checkin/checkin.pdf`](checkin/checkin.pdf) | The 2-page check-in (12 Nov 2026) | Current status: results, progress on each hypothesis, surprises, open questions, timeline |
| [`plan/project_plan.pdf`](plan/project_plan.pdf) | 32-page plan with a theory guide (sections T1–T11) | The statistics behind the method, milestones, who does what |
| [`figures/ablate/ablation_tables.md`](figures/ablate/ablation_tables.md) | Ablation tables | Effect of budget `m`, fit points `k`, proxy budget `K`, adaptive design |

<details>
<summary><b>Where the plan and the explainer are out of date</b> (they were written on 5 Nov, before the code)</summary>

The code and this README are current. The differences:

- **E2** works on the individual draws, repeats included. That is what makes it equal E1 exactly under
  random testing. The plan describes an earlier version that merged repeated draws.
- **The E2 guard** is unit-free (a slope test against the end-point secant, plus an over-extrapolation test).
  The plan describes a fixed slope cutoff of −0.05.
- **The main grid** has 72 cells (2 mixtures × 3 `eps` × 12 proxy settings), with every design evaluated
  inside each trial. The plan says 108.
- **The discovery formula** `1 − (1 − q(R))^m` is used for fixed designs only. The plan's product form does
  not hold for adaptive designs.
- **The full-pool quantile** is a benchmark, not a lower bound on error. The plan calls it an "oracle floor".
- **Schwarzer & Niekum** revised their paper on 9 Nov (arXiv v4). The rank-term constant we reproduce is now
  0.793 (the plan quotes 0.794 from v3), and their appendix letters changed.
- **The explainer's pilot table** (200 trials) is superseded by the results above. In particular a blind
  proxy is not uniformly worse on RMSE.
- **The final report** may be 4–8 pages, single or double column, with a contribution statement for each of
  us. The plan assumes about 4 two-column pages.

</details>

## Repository map

```
src/tailsim/          the simulator (Python package)
  distributions.py      score distribution: ordinary + rare kind, exact Q(N)
  pool.py               one pool of n tasks: gold scores, proxy scores, rare flags
  proxy.py              proxy model (noise, detection rate) and its quality measures
  designs.py            how the m tasks are chosen: uniform, top-K, rank-exp, batch-adaptive
  estimators.py         E1, E2 (raw and guarded), E3
  trial.py              one paired trial: one pool, every design × forecaster × N
  metrics.py            RMSE etc., paired bootstrap, the H1 test, Holm correction
  config.py             YAML config -> list of cells
experiments/
  configs/              pilot.yaml (2 cells), main.yaml (72 cells), ablate.yaml (36 cells), confirm.yaml
                        (main on a fresh seed), robust_normal.yaml and robust_lognormal.yaml (24 cells each)
  run_cell.py           run the trials of one cell (or all of them)
  make_tasks.py         expand a config into Slurm array tasks
scripts/              aggregate.py, plots.py, ablation_report.py, switch_point.py, blind_check.py,
                      report_figures.py, calibrate_proxy.py, add_cis.py,
                      recompute_headline.py, sync_unity.sh
slurm/                job scripts for Unity and COOK (cook_run.sbatch); postprocess.sh is shared
tests/                sanity checks (see below)
results/summary/      per-cell summaries, paired comparisons, primary-family test (committed)
results/raw_sample/   200 raw trials for each of the three headline cells, and all 2,000 trials of
                      lognormal cell 1 for the cliff figure (committed)
figures/              all figures and the ablation tables; figures/report/ holds the report's table and figures
checkin/              the check-in: LaTeX source, PDF, figure script
checkin_additions/    extra runs behind the check-in: softmax baseline, matched-label comparison,
                      blow-up reproduction, with their outputs
plan/                 the plan and the plain-language explainer (PDFs)
```

## Run it yourself

On a laptop (the pilot takes about a minute):

```bash
pip install -e ".[dev]"
pytest                                                    # sanity checks, a few seconds
python experiments/run_cell.py --config experiments/configs/pilot.yaml --all --out-dir results/raw/pilot
python scripts/aggregate.py results/raw/pilot --out-dir results/summary/pilot --config experiments/configs/pilot.yaml
python scripts/plots.py results/summary/pilot --out figures/pilot
```

The full sweeps on Unity:

```bash
bash scripts/sync_unity.sh push                    # laptop: send code to ~/tail-adaptive-eval (rsync)
# on a Unity login node, from ~/tail-adaptive-eval:
bash slurm/setup_unity.sh                          # once: python/3.12.3 venv in ~/venvs/tailsim
bash slurm/submit.sh experiments/configs/main.yaml # job array + an aggregation job that runs afterwards
squeue -u $USER
bash scripts/sync_unity.sh pull                    # laptop: fetch summaries and figures when done
```

Each array task is one cell and one chunk of 500 trials, about 30 s on one core. Tasks are safe to rerun:
existing outputs are skipped and writes are atomic, so preemptible partitions are fine. Every output records a
hash of its config, and rerunning after a *config* change stops with an error instead of mixing results.

**After a code change, move the old `results/raw/<name>` directory aside on Unity before resubmitting.** The
hash covers the config, not the code, so otherwise every task is skipped as already done.

Raw per-trial files stay on Unity (`results/raw/`, git-ignored). Summaries and figures are small and
committed.

## What the output files contain

- `results/summary/<config>/summary.csv`: one row per cell × design × forecaster × N with RMSE, bias, SD,
  median and 90th-percentile absolute error, too-low rate, mean shortfall, RMSE against the pool quantile,
  discovery rate, effective sample size, E2 guard rate, E1 degenerate-fit rate, proxy recall and AUROC.
- `results/summary/<config>/comparisons.csv`: every method against random testing + E1 on the same trials
  (paired bootstrap, 95% intervals, one-sided p-values). Exploratory and unadjusted.
- `results/summary/<config>/primary.csv`: the confirmatory H1 family declared in the config's `primary:`
  block, with Holm-adjusted p-values.
- `results/summary/<config>/completeness.csv`: trials found per cell.
- `figures/<config>/`: RMSE, too-low rate and discovery against `alpha`, and the crossover plot against proxy
  recall.

## How we know the code is right

The tests are the plan's sanity checks S1–S8, run on every push:

- The exact `Q(N)` agrees with Monte Carlo.
- E1 reproduces the bias Schwarzer & Niekum derive for it (0.79 against their 0.793 at `k = 10`, `N/m = 10`).
- E2 equals E1 exactly when all weights are 1, repeated draws included, and its guard never fires under
  random testing.
- Weighted "fraction above a threshold" estimates are unbiased for fixed and adaptive designs.
- No weight exceeds `1/alpha`.
- The discovery rate matches `1 − (1 − q(R))^m` for fixed designs.
- A fit with no spread (the top `k` draws are all the same task) always takes its declared fallback.

All main-grid and ablation runs are complete (`results/summary/*/completeness.csv`). The forecasters that the
results rely on (E1 under random testing, guarded E2, E3) returned a number in every trial. In the main grid
no fit was ever without spread. In the ablation the unguarded line fit (`E2raw`) is undefined in 2.7% of
forecasts, mostly with `K = 100`; these are counted in the `n_nan` column, and guarded E2 uses E3 for them.

## Status and next steps

- **Done:** experiment freeze (1 Dec), H1 frozen, confirm and robustness runs, report figures
  (`python scripts/report_figures.py --out figures/report`).
- **Dropped:** the batch-adaptive design and the doubly robust estimator.
- **15 Dec:** final report due.

## References

1. Jones et al., *Forecasting Rare Language Model Behaviors*, arXiv:2502.16797, 2025.
2. Schwarzer & Niekum, *Training Agents to Fail Predictably: Fine-Tuning for Forecastable Tail Risk*,
   arXiv:2605.15134, 2026.
3. Kossen et al., *Active Testing: Sample-Efficient Model Evaluation*, ICML 2021.
4. Hesterberg, *Weighted Average Importance Sampling and Defensive Mixture Distributions*, Technometrics
   37(2), 1995.
