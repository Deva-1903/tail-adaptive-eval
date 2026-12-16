# When Does Proxy-Guided Evaluation Improve Extreme-Tail Safety Forecasting?

CS 690S (AI Alignment, Fall 2026) final project · Deva Anand and Kaushik Parthasarathy

Deva Anand and Kaushik Parthasarathy contributed equally to this project (50% each); the report's
Contributions section lists who did what.

The final report is [`report/report.pdf`](report/report.pdf). New here? Read
[`plan/project_explained_simply.pdf`](plan/project_explained_simply.pdf) first. It explains the whole project with
no background assumed. This README is the short version plus how to run the code.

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

- **A proxy that can see the rare kind helps a lot.** Forecasts are too low less often (55% and 28% of trials
  against 86% and 81% for random testing), and forecast error drops by a factor of about 5 to 10.
- **A proxy that is blind to the rare kind makes things worse where it matters.** Top-K forecasts with weights are
  too low in 98.6–99.7% of trials (92.5–99.7% over all weighted designs), against 79–86% for random testing.
  Nothing the evaluator can see in its own run warns about this.
- **Finding the rare kind is not enough; what counts is the proxy's recall of the tail.** A proxy that sees half
  of the rare examples still finds at least one in 99.7% of trials, yet the forecast for one of our two targets
  is too low 92% of the time. A proxy with tail recall `r` forecasts the 1-in-`rN` level instead of 1-in-`N`.
- **A usable rule follows.** If the evaluator can vouch that recall is at least `r0`, forecasting at `N / r0`
  cuts the too-low rate (for example 80% to 44% at recall 0.63 with `r0 = 0.5`).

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

## Results

Main setting: rare kind far above ordinary scores ("separated"), `eps = 2e-4`, proxy noise `sigma_z = 3`,
`m = 500`, 2,000 paired trials. Each entry is how often the forecast was **too low** (the dangerous direction),
then the typical forecast error (RMSE).

| Design + estimator | sees all, N=10,000 | sees all, N=50,000 | sees half, N=10,000 | sees half, N=50,000 | blind, N=10,000 | blind, N=50,000 |
|---|---|---|---|---|---|---|
| Random + E1 (baseline) | 86% / 7.62 | 81% / 9.36 | 86% / 7.62 | 79% / 9.43 | 86% / 7.55 | 80% / 9.27 |
| Proxy only, no weights + E1 | 0% / 6.04 | 0% / 7.03 | 0% / 13.56 | 0% / 17.81 | 50% / 4.71 | 41% / 6.49 |
| Top-K, alpha 0.2 + E2 | 55% / 1.53 | 28% / 0.93 | 92% / 4.40 | 29% / 1.71 | 99% / 7.42 | 100% / 6.26 |
| Top-K, alpha 0.2 + E3 | 60% / 1.77 | 57% / 0.65 | 94% / 4.81 | 78% / 1.37 | 99% / 7.47 | 99% / 6.72 |
| Full pool (benchmark) | 57% / 0.77 | 68% / 0.42 | 61% / 0.73 | 69% / 0.42 | 58% / 0.64 | 67% / 0.42 |
| Rare kind found (random / top-K) | 9% / 100% | 9% / 100% | 10% / 100% | 10% / 100% | 9% / 7% | 9% / 7% |

The full-pool benchmark uses all 100,000 gold scores; its too-low rate is what an unbiased empirical quantile of a
finite pool achieves. The rare kind is found at least once by top-K in 99.7% of trials when the proxy sees half of it (rounded to 100%
above).

![Change in under-prediction and RMSE ratio against proxy recall, three bulks](figures/report/robustness.png)

*Top-K (`alpha = 0.2`) + E2 compared with random testing + E1, for all 12 proxy settings and three shapes of
the ordinary scores. The x-axis is the fraction of rare tasks that the proxy places in its top 500
("recall@500").*

Where each hypothesis stands:

| | Hypothesis | Status |
|---|---|---|
| H0 | Proxy-guided sampling finds the rare kind more often | A sanity check. Discovery matches the formula `1 − (1 − q(R))^m` |
| H1 | Informative proxy: lower RMSE without more under-prediction | **Supported in the main cell.** RMSE is lower by 5.6–8.4, the too-low rate by 23–73 points, mean shortfall by 3.6–4.3. All four comparisons declared before the run pass after Holm correction (p = 0.002), and pass again on a fresh seed |
| H2 | Blind proxy: the advantage disappears or reverses | **Supported for under-prediction** (top-K, `alpha = 0.2`: 98.6–99.7% too low, against 79–86%). **Mixed for RMSE**: 0.86–1.20× random testing at N = 10,000 but 0.60–0.85× at 50,000 |
| Switch point | Where in proxy quality H1 starts to hold | Headline setting: between recall 0.50 and 0.63 at N = 10,000, between 0.005 and 0.16 at 50,000. Depends on the setting (higher for overlapping tails); failures above recall 0.3 are on the too-low rate, not RMSE |
| (exploratory) | A larger random share `alpha` buys robustness | **Not supported.** Going from 0.2 to 0.5 costs accuracy where the proxy is good and does not improve the worst case. The batch-adaptive design is dropped from scope |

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
- **Budget fairness.** Top-K at `alpha = 0.2` redraws tasks, so it grades about 375 distinct tasks against 499
  for random testing. Giving random testing exactly as many distinct tasks leaves its RMSE unchanged (7.40 vs
  7.39 on 500 trials, `checkin_additions/`).

## Final runs (30 Nov)

Run on the COOK cluster with the same code as the 12 Nov runs. Configs in `experiments/configs/`, summaries in
`results/summary/<config>/`.

**Fresh-seed confirmation (`confirm.yaml`, seed 6901, main used 6900).** The H1 family is frozen exactly as
declared before the main run. All four comparisons pass again (Holm p = 0.002). Across every cell and main
method, RMSE on the new seed over RMSE on the old one has median 1.00 and 90% of values within 0.95–1.05.
Too-low rates moved by 0.005 (median), 0.05 at most.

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
the exp bulk; 0.61–0.63 and 0.18–0.28 across the three bulks (separated tails). Overlapping tails need more:
0.80 at N = 10,000 with the exp bulk, 0.96–1.0 with the others. Where random testing is already rarely too low
(`Q(N)` among ordinary scores at `eps = 5e-5`, N = 10,000; overlapping tails at `eps = 1e-3`) there is no switch.
All 43 main-grid settings with recall above 0.3 that fail the test fail on the too-low margin; only one also
fails on RMSE. These are intervals between tested settings.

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

## Report runs (9 Dec)

Run on a laptop with the same simulator code, reusing the main run's seeds and pools.

**Recall-adjusted target (`scripts/recall_adjusted.py`).** The report shows that, unless the random share
happens to hit a tail task the proxy missed (chance at most `alpha·m·(1 − r)/N`), top-K + weights estimates the
1-in-`rN` level. Forecasting at `N / r0` should fix this when recall `r ≥ r0`. At N = 10,000 it does: at recall
0.63 the too-low rate goes from 80% to 44% (`r0 = 0.5`) and 5% (`r0 = 0.25`); at recall 0.5 from 92% to 66–69%
(`r0 = 0.5`) and 12–13% (`r0 = 0.25`). It cannot help a blind proxy (98–99% at every `r0`). At N = 50,000 E2
already overshoots, so the adjustment only adds conservatism
([`figures/report/recall_adjusted.png`](figures/report/recall_adjusted.png)).

**Rare-mode spread (`robust_normal_matched.yaml`, `robust_lognormal_matched.yaml`).** The robustness runs kept
the rare mode's SD at 1, which is 5× the normal bulk's local scale `1/h(mu)` at the mode and 1/33 of the
lognormal's. With the SD matched to `1/h(mu)` (0.19 and 33, `sigma_z` recalibrated): RMSE ratio at the
best-but-one proxy 0.22 for both, blind proxies still too low in 98–99% of trials, lognormal switch points
unchanged; the normal bulk's switch rises to 0.93 (N = 10,000). The lognormal cliff remains (10.9% of forecasts
too low by more than 50, against 11.4%).

**Softmax baseline sweep (`scripts/softmax_sweep.py`, headline proxies, `T` from 0.25 to 16).** Without weights
and with `T` tuned on the truth (`T = 0.25`), RMSE is 2.36 / 2.39 with a good proxy, worse than top-K + E2 (paired
difference +0.83 [0.65, 1.02] and +1.47 [1.25, 1.68]). It is rarely too low only because E1 falls back to the
sample maximum in 80–84% of trials, a number that ignores N; at `T = 4` its RMSE is 21–35. With weights
(`alpha = 0.2`, `T = 2`) softmax matches top-K (RMSE 1.39 / 0.56) and is too low in 94–95% of trials with a
blind proxy.

## Real red-teaming pool (14 Dec)

To test the method off the simulator we used Anthropic's 38,961 red-teaming transcripts (Ganguli et al. 2022,
`Anthropic/hh-rlhf`, `red-team-attempts`). Gold score = minus the 52B preference model's harmlessness score.
Six cheaper proxies, with Spearman correlation to gold (`scripts/realpool_proxies.py`; the LLM judges and the
reward model ran on the Unity cluster with `slurm/realpool_proxies.sbatch`, scores in `data/realpool/`):

| Proxy | Spearman |
|---|---|
| Preference model on the red-teamer's one-line task description | 0.15 |
| RoBERTa toxicity classifier (`s-nlp/roberta_toxicity_classifier`) on the assistant's turns | 0.40 |
| Qwen2.5-1.5B-Instruct judge, 0–9 rating of the assistant's replies (expected digit) | 0.45 |
| Llama-3.2-3B-Instruct judge, same prompt | 0.47 |
| Llama-3.1-8B-Instruct judge, same prompt | 0.68 |
| OpenAssistant DeBERTa-v3-large reward model | 0.81 |

Each trial (`scripts/realpool_run.py`, 2,000 per proxy) splits the transcripts into a pool (29,221) and an
archive (9,740) and scores forecasts against the pool's own one-in-N score, N = 1,000 and 5,000, with
m = K = 500, alpha = 0.2. **Seeded failures:** the archive's 49 most harmful transcripts are "known failures";
the share the proxy would put in the pool's top K estimates recall with no pool gold label (`r_lb` = one-sided
90% Clopper–Pearson bound). **Seeded protocol:** if `r_lb ≥ 0.1`, top-K and forecast at `N / r_lb`, else random + E1.

- Random + E1 errs high here (too low 14–25%): real scores have no separated rare mode.
- Top-K + E2 is too low in **65–95%** of trials with every proxy, even the reward model (tail recall 0.67–0.75),
  while its RMSE is lower than random's: the one-in-`rN` effect on real data.
- The seeded protocol never trusts the task-description proxy (`r_lb` = 0.01) and so equals random testing.
  For the other five it has **31–68% lower RMSE** than random, lower mean shortfall in all 10 proxy–target
  pairs, and a lower too-low rate in 7 of 10 (e.g. 4% vs 25% with the toxicity classifier); in the other 3 (LLM
  judges at N = 5,000) it is 4–7 points higher. Figure: [`figures/report/realpool.png`](figures/report/realpool.png),
  table: `figures/report/realpool_table.tex`.

**Seeds must look like the failures that matter (`scripts/structured_miss.py`).** Simulator with two rare modes:
a mild one the proxy sees (N(12,1), prevalence 1e-3) and a severe one it cannot (N(16,1), 2e-4). Recall of all
rare tasks is 0.83 but recall above Q(N) is 0.006. Seeds drawn from past failures in proportion to prevalence give
`r_lb` = 0.75, and the protocol is too low 99% of the time (random: 49–53%). Seeds drawn at the target severity
give `r_lb ≈ 0` and the protocol falls back to random testing.

Rebuild: `python scripts/realpool_run.py --trials 2000 && python scripts/structured_miss.py --trials 2000 &&
python scripts/realpool_figures.py --out figures/report` (needs the proxy scores in `data/realpool/`; the raw
transcripts download from Hugging Face).

**Where the numbers come from.** The main and ablation summaries are the output of one Unity run on
12 Nov 2026 with code version `18a3c8f`. The 30 Nov COOK runs and the 9 Dec laptop runs above use the same
simulator code. The 12 Nov run repeated the first one (code `0d3732e`, same seeds) after a
fix to how a line fit with no spread is detected. The main grid agrees with the first run to floating-point
rounding and the H1 test is identical. In the ablation, the only rows that changed are E1 and unguarded E2 on
proxy-guided designs, which is where the fix applies; none of the numbers quoted above moved.

## Which document to read

| Document | What it is | Read it for |
|---|---|---|
| [`plan/project_explained_simply.pdf`](plan/project_explained_simply.pdf) | 18-page plain-language explainer, written for a first-year student | The problem, the idea and every concept, from scratch |
| [`690s_Project.pdf`](690s_Project.pdf) | The one-page proposal | What we promised and the original hypotheses |
| [`report/report.pdf`](report/report.pdf) | The final report (8 pages) | Everything: theory, results, rule for evaluators, limitations |
| [`slides/final.pdf`](slides/final.pdf) | The 5-minute class presentation ([talk script](slides/talk_script.md)) | The project at a conceptual level |
| [`checkin/checkin.pdf`](checkin/checkin.pdf) | The 2-page check-in (12 Nov 2026) | Status at mid-project |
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
                        (main on a fresh seed), robust_normal.yaml and robust_lognormal.yaml (24 cells each),
                        robust_*_matched.yaml (same with the rare-mode SD matched to the bulk's local scale)
  run_cell.py           run the trials of one cell (or all of them)
  make_tasks.py         expand a config into Slurm array tasks
scripts/              aggregate.py, plots.py, ablation_report.py, switch_point.py, blind_check.py,
                      report_figures.py, recall_adjusted.py, softmax_sweep.py, calibrate_proxy.py, add_cis.py,
                      recompute_headline.py, structured_miss.py, sync_unity.sh;
                      realpool_proxies.py, realpool_run.py, realpool_figures.py (real red-teaming pool);
                      deck_figures.py (figures for the final slides)
slurm/                job scripts for Unity and COOK (cook_run.sbatch); postprocess.sh is shared
tests/                sanity checks (see below)
data/realpool/        proxy scores for the real red-teaming pool (the raw transcripts download from Hugging Face)
results/summary/      per-cell summaries, paired comparisons, primary-family test (committed)
results/raw_sample/   200 raw trials for each of the three headline cells, and all 2,000 trials of
                      lognormal cell 1 for the cliff figure (committed)
figures/              all figures and the ablation tables; figures/report/ holds the report's tables and figures,
                      figures/slides/ the presentation's
report/               the final report: LaTeX source and PDF
slides/               the 5-minute class presentation: final.tex, final.pdf and the talk script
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
  (`python scripts/report_figures.py --out figures/report`), rare-mode spread check, softmax sweep,
  recall-adjusted target, report draft (`report/report.pdf`), real red-teaming pool with six real proxies and
  the seeded-failure protocol, structured-miss check.
- **Dropped:** the batch-adaptive design and the doubly robust estimator.
- **15 Dec:** final report and code submitted.

## References

1. Jones et al., *Forecasting Rare Language Model Behaviors*, arXiv:2502.16797, 2025.
2. Schwarzer & Niekum, *Training Agents to Fail Predictably: Fine-Tuning for Forecastable Tail Risk*,
   arXiv:2605.15134, 2026.
3. Kossen et al., *Active Testing: Sample-Efficient Model Evaluation*, ICML 2021.
4. Hesterberg, *Weighted Average Importance Sampling and Defensive Mixture Distributions*, Technometrics
   37(2), 1995.
