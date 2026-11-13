# tail-adaptive-eval: full findings (audit plus six additions)

Self-contained summary for outside analysis. Two parts: (A) a read-only audit of the repo against the project spec, (B) six additive improvements built and run on a branch `checkin-additions`. Everything ran locally; no Slurm or Unity job was submitted; no em dashes used.

## 0. Project and spec

CS 690S project: "When Does Adaptive Evaluation Improve Extreme-Tail Safety Forecasting?" Synthetic study.

- Pool of n = 100,000 tasks. Scores from a mixture: common group Exp(1) (about 2.7x rarer per score point) plus a rare dangerous group (prevalence eps = 2e-4, Gaussian mean 16, sd 1).
- Each method may reveal only m = 500 true ("gold") scores. A cheap proxy score exists for every task (good, noisy, half-blind, fully blind).
- Target: one-in-N quantile Q(N), N in {10,000; 50,000}. Truth: Q(10,000) = 16.0, Q(50,000) = 17.3.
- Sampling with replacement from q(i) = alpha/n + (1 - alpha) g(i), weight w = (1/n)/q recorded at pick time, alpha in {0, 0.2, 0.5, 1}.
- Estimators: E1 = unweighted inverse-OLS line through top k = 10 draws with Weibull positions j/(m+1). E2 = same line with weighted rarity (equals E1 at alpha = 1), plus a guard that falls back to E3. E3 = weighted empirical quantile, no extrapolation.
- Metrics: RMSE vs true Q(N), under-prediction rate and magnitude, rare-mode discovery rate, effective sample size, bootstrap CIs. Paired trials (same pool, same random numbers for all methods).

Repo: https://github.com/Deva-1903/tail-adaptive-eval at commit 6272a6b (main). Package `tailsim` in `src/tailsim/` (distributions, proxy, pool, designs, estimators, trial, metrics, config), runner `experiments/run_cell.py`, aggregation `scripts/aggregate.py`, committed summaries in `results/summary/`, 31 original tests.

## PART A. Audit (read-only)

Clone verified: up to date with origin, `git fsck` clean, 31 tests pass. Main grid: 72 cells x 2000 trials; ablation: 36 cells x 1000; pilot: 2 cells x 200. All complete.

### A1. Code versus spec (line refs are `file:line`)

| Item | Verdict | Evidence |
|---|---|---|
| Mixture and eps | PASS | `distributions.py:58`; eps 5e-5, 2e-4, 1e-3 |
| Exp bulk, Gaussian rare | PASS | `distributions.py:36, 53`; N(16,1); ratio e = 2.72 |
| Proxy noise | PASS | `proxy.py:33`, sigma in {1,3,5,7} |
| Blind proxy | PASS | `proxy.py:29-32`: undetected rare tasks redrawn from bulk (detect 0 = blind, 0.5 = half) |
| Exact true Q(N) | PASS | brentq on exact S(s) = 1/N, `distributions.py:60-68` |
| With replacement | PASS | `designs.py:65-69`, inverse-CDF on uniforms |
| q recorded per pick | PASS | `designs.py:89`; adaptive design records before refit (`:134`) |
| alpha mixture | PASS | `designs.py:62`. g is top-K uniform or rank-exp, not a score-proportional distribution |
| Weight | PASS | `1/(n*q)`, `designs.py:80` |
| Plotting positions j/(m+1) | PASS | `estimators.py:61-62` |
| k = 10 | PASS | top-10 draws, repeats kept as separate draws |
| Inverse OLS and read-off | PASS | regress logS on x, forecast `-(log N + b)/a`, `estimators.py:31-50` |
| E2 weighted rarity | PASS | `log(C_j/(m+1))`, C_j cumulative weight of j highest draws, `estimators.py:84-86` |
| E3 weighted quantile | PASS | `estimators.py:123-130` |
| RMSE | PASS | `metrics.py:15`; non-finite errors dropped inside `error_summary` but `n_nan` reported |
| Under-prediction rate, magnitude | PASS | `metrics.py:17`; shortfall averaged over all trials (0 when over) |
| Discovery rate | PASS | `n_rare_draws > 0` (draws, not distinct tasks) |
| ESS | PASS | Kish, `estimators.py:133` |
| Bootstrap CIs | UNCLEAR | only paired bootstrap on method-minus-baseline differences; none on RMSE, under-rate or discovery; `wilson()` defined but unused (fixed in Part B) |
| Pairing | PASS | one pool and one u per trial for all designs, `trial.py:20-22` |
| Seeding | PASS | `SeedSequence([root, cell, trial]).spawn(2)`; rerun bit-identical |
| Raw per-trial saved | UNCLEAR | runner writes parquet, but `results/raw/` is git-ignored and lives on Unity (fixed with a sample in Part B) |

### A2. Sanity checks (own scripts, 1000 trials unless noted)

| Check | Verdict | Result |
|---|---|---|
| C1 true Q | PASS | Q(10,000) = 16.0014, Q(50,000) = 17.2824; S(Q) = 1e-4 and 2e-5 |
| C2a random E1, fraction with no rare task | PASS | 0.904 observed, 0.905 theory (1 - eps)^m |
| C2b random E1 mean forecast "about 9.7" | FAIL | 12.90 over all trials; 10.85 over no-rare trials; median 10.85; rare-found trials mean 32.2. The spec's 9.7 is not reproduced under any definition; README says "around 10 to 11" |
| C3 guided alpha = 0.2, weights | PASS | mean sum w = 500.0 (range 383 to 642); max w = 5.0000 (= 1/alpha); rank-exp mean 496.8, max 5.0 |
| C4 E2 equals E1 at alpha = 1 | PASS | 1000/1000 trials, both N, rtol 1e-12 |
| C5 naive guided unweighted E1 too high | PASS | top-K alpha 0.2: 22.5; alpha 0: 21.1; truth 16.0; uniform 12.9 |
| C6 weighted rare share unbiased | PASS | top-K alpha 0.2: 2.05e-4 +- 1.0e-5; rank-exp alpha 0.2: 1.99e-4 +- 2.2e-6 |
| C7 shared pool and random numbers | PASS | uniform rows identical whether other designs run or not; deterministic rerun bit-identical |

### A3. Results audit

- README table numbers match the committed summaries. Sep mixture, eps 2e-4, sigma 3:
  - uniform+E1: RMSE 7.62 (86% under) at N=10,000, 9.36 (81%) at 50,000.
  - top-K alpha 0.2 + E2: 1.53 (55%) and 0.93 (28%); + E3: 1.77 and 0.65.
  - half-recall proxy E2: 4.40 (92%); blind E2: 7.42 (99%) and 6.26 (100%).
  - discovery: uniform 9%; guided 100% (good), 99.7% (half), 7% (blind).
- The "about 7.2 random vs about 1.4 guided" figure is from the 200-trial pilot (sigma 1: 7.28 vs 1.27), not the main run (7.62 vs 1.53). Label the source.
- Fresh independent 500-trial rerun (cell 13) with bootstrap CIs: uniform E1 7.40 [6.97, 7.83]; top-K 0.2 E2 1.65 [1.45, 1.88] at N=10,000 and 0.95 [0.85, 1.03] at 50,000. Every committed main-run value lies inside the CI.
- H1 primary family: all 4 tests confirmed after Holm (p = 0.002; the bootstrap p floor at B=2000 is 1/2001).
- Ablation: 162 NaN rows, all in unguarded E2raw (worst `topk_K100_a0.2`, up to 909 of 1000 trials). Guarded E2 has no NaN. `error_summary` drops non-finite errors silently, so E2raw ablation RMSE excludes those trials (`n_nan` is reported).
- Guard rate max in main grid: 21.6% (blind, eps 1e-3); at most 0.3% for sigma <= 3 with full detection (matches README).

### A4. Silent-failure risks

| Risk | Finding |
|---|---|
| Weights not normalised | Never normalised; sum w random (383 to 642). Horvitz-Thompson form, consistent, but not self-normalised |
| q recorded after the fact | No; recorded at draw time |
| Proxy leaks true score | By construction z = y + noise (intended). Rare flags never enter any design. No leak into methods |
| Pool/truth leakage | Q from the analytic mixture; pool benchmark only in an extra column |
| NaN/inf dropped | Main grid 0 non-finite; ablation E2raw has NaN (above); `error_summary` can hide regressions |
| Crashed trials skipped | No try/except; crash kills the chunk; `completeness.csv` checks counts; all complete |
| Stale-code reuse | Config hash covers config, not code; a rerun after a code change is silently skipped. Real risk |
| Blind-proxy E2 blow-up | Reproduced (below) |
| Guard present | `e2_unstable` (`estimators.py:100-105`): fewer than 3 distinct scores, non-finite or non-negative slope, secant ratio < 0.2, or extrapolation > 5 fit-window widths. Falls back to E3 |

Blind blow-up (300 trials, blind proxy, top-K alpha 0.2): unguarded E2raw RMSE 483 (eps 2e-4) and 1139 (eps 1e-3), worst forecast 4365 against truth 16.0. Guarded E2: max error 9.7. Mechanism, trial 107: top 10 draws have scores [15.91, 11.56, 9.04, 8.2, 8.03, ...] with weights [5.0, 0.01 x 9]. The single rare task was found only through the uniform component (weight 1/alpha = 5); the other nine are proxy top-K items (weight about 0.0125). Cumulative weight goes 5.0, 5.01, 5.01, ... so log C_j is flat over ranks 2 to 10, the OLS slope collapses, and the extrapolation sits 412 fit-window widths away. Guarded E2 in the blind case under-predicts 99.3% (N=10,000) to 100% (N=50,000) of the time at eps 2e-4 (see blowup_repro.txt): the guard prevents explosions but cannot fix absence of the rare mode.

Other: uniform E1 bias -3.26 with RMSE 7.62 is a mixture of two modes (about 90% near 10.9, about 10% near 32); mean and RMSE both mislead, so report median and under-rate.

### A5. Audit recommendations (at the time of the audit)

1. Make non-finite errors visible in `error_summary`.
2. Add a code version to the run hash.
3. Commit a compact raw sample.
4. Report CIs in `summary.csv` (use `wilson`).
5. Test the blind weight-heterogeneity failure.
6. Define "naive proxy-only" explicitly (alpha = 0 is top-K uniform, not score-proportional).
7. State the weighting convention; add self-normalised E3 as an ablation.
8. Correct the "9.7" expectation (about 10.85 for no-rare trials).
9. Equal-distinct-label comparison (guided top-K alpha 0.2 grades about 375 distinct tasks versus 499 for uniform).

Items 3, 4, 5, 6 (partly), 7, 9 are what Part B implements.

## PART B. Six additive improvements (branch `checkin-additions`)

Not committed, not pushed. Tests: 31 passed before, 38 pass after (7 new). Only appended lines changed in existing files (`designs.py`, `estimators.py`: 41 added lines, 0 deleted). `run_cell.py` unmodified. Setting for all tables: sep mixture, eps 2e-4, sigma_z 3, m 500, k 10; good proxy = cell 13 (detect 1.0), half = cell 17 (0.5), blind = cell 21 (0.0). Numbers are RMSE (under-prediction rate) unless stated.

### B1. Confidence intervals
`scripts/add_cis.py`: bootstrap 95% CI on RMSE (B=2000, resample trials) and Wilson 95% CI on under-rate and discovery. Tested on the 200-trial sample (output `checkin_additions/ci_sample/summary_ci.csv`).

| method (good proxy, N=10,000, 200 trials) | RMSE [CI] | under [Wilson] | discovery [Wilson] |
|---|---|---|---|
| uniform + E1 | 7.71 [6.96, 8.44] | 0.835 [0.777, 0.880] | 0.115 [0.078, 0.167] |
| top-K 0.2 + E2 | 1.76 [1.39, 2.13] | 0.610 [0.541, 0.675] | 1.000 [0.981, 1.000] |
| top-K 0.2 + E3 | 2.06 [1.64, 2.46] | 0.655 [0.587, 0.717] | 1.000 [0.981, 1.000] |

Supports the claim: no interval overlap.

### B2. Raw sample
`results/raw_sample/cell{013,017,021}_chunk00.parquet`, 200 trials each (existing runner, 936 KB). `scripts/recompute_headline.py` rebuilds:

| proxy | N | uniform+E1 | top-K 0.2 + E2 | top-K 0.2 + E3 | discovery uniform / guided |
|---|---|---|---|---|---|
| good | 10,000 | 7.71 (0.83) | 1.76 (0.61) | 2.06 (0.66) | 0.115 / 1.000 |
| good | 50,000 | 9.68 (0.81) | 0.94 (0.33) | 0.86 (0.61) | 0.115 / 1.000 |
| half | 10,000 | 7.02 (0.88) | 4.22 (0.90) | 4.68 (0.93) | 0.075 / 1.000 |
| half | 50,000 | 8.44 (0.81) | 1.55 (0.26) | 1.13 (0.82) | 0.075 / 1.000 |
| blind | 10,000 | 7.39 (0.86) | 7.38 (0.99) | 7.44 (0.99) | 0.080 / 0.065 |
| blind | 50,000 | 9.08 (0.80) | 6.21 (1.00) | 6.68 (0.99) | 0.080 / 0.065 |

Supports both halves of the claim: large gain with a good proxy; with a blind proxy RMSE is unchanged at N=10,000, under-prediction rises from 0.86 to 0.99, discovery does not improve.

### B3. Regression test for the blind blow-up
`tests/test_blind_weight_blowup.py`: m=500 distinct draws, top-10 scores with weights [5.0, 0.01 x 9]. Asserts unguarded `e2_raw` is more than 10 fit-window widths above the top score (and `extrap_ratio` > 10), `e2_unstable` fires with config thresholds (0.2, 5.0), and the E3 fallback is finite and within the sampled range. Passes. Caveat: the guard rule lives inline in `trial.py`, so the test reproduces it rather than calling shared code; a helper `e2_guarded()` would remove that duplication.

### B4. Score-proportional proxy-only baseline
`SoftmaxDesign`, `softmax_q`, `draw_softmax` appended to `designs.py`: q = alpha/n + (1 - alpha) softmax(z/T), T=1 default. Test: q sums to 1, recorded q matches, weights = 1/(n q), max weight <= 1/alpha. Run via `checkin_additions/run_extras.py` (trial.py untouched), 500 paired trials.

Good proxy, N=10,000:

| design | est | RMSE [CI] | under | discovery | ESS | distinct |
|---|---|---|---|---|---|---|
| softmax a=0 | E1 | 2.89 [2.68, 3.11] | 0.00 | 1.000 | 5 | 22 |
| softmax a=0 | E2 | 3.47 [3.02, 3.91] | 0.67 | 1.000 | 5 | 22 |
| softmax a=0 | E3 | 3.52 [3.08, 3.93] | 0.68 | 1.000 | 5 | 22 |
| softmax a=0.2 | E1 | 2.93 [2.71, 3.14] | 0.00 | 1.000 | 101 | 119 |
| softmax a=0.2 | E2 | 4.03 [3.62, 4.41] | 0.67 | 1.000 | 101 | 119 |
| softmax a=0.2 | E3 | 4.19 [3.81, 4.56] | 0.70 | 1.000 | 101 | 119 |
| top-K 0.2 (reference) | E2 | 1.65 [1.43, 1.89] | 0.56 | 1.000 | 100 | 375 |

At N=50,000: softmax a=0 E1 2.55 (under 0.16), E3 0.75, E2 0.81; top-K 0.2 E2 0.95, E3 0.73. Blind (cell 21) N=10,000: softmax a=0 E1 4.70 (0.76, discovery 0.032), E2 7.65 (0.99); softmax a=0.2 E1 4.61, E2 7.65 (0.98), discovery 0.056.

Reading: T=1 is extremely sharp (about 22 distinct tasks at alpha 0, ESS 5). It finds the rare group as reliably as top-K with a good proxy; unweighted E1 over-predicts far less than under top-K (2.9 vs 8.4), because the sample is nearly all rare tasks. Weighted E2/E3 are worse than top-K at N=10,000 due to few distinct labels. T was not tuned. Effect on claim: supports with a caveat: a score-proportional naive baseline with unweighted E1 (RMSE 2.9) is much stronger than the top-K naive baseline (5.84) and narrows the gap to E2 (1.65), so "naive proxy-only is bad" should be stated carefully. Blind proxies still give no help.

### B5. Equal distinct-label comparison
`uniform_matched` in `run_extras.py`: per trial, take d = number of distinct tasks guided top-K 0.2 received (mean 375), continue uniform draws (shared u first, then extra uniforms from a separate seeded stream) until exactly d distinct tasks; E1/E3 with m = d, unit weights. 500 trials, good proxy:

| method | N | RMSE [CI] | under |
|---|---|---|---|
| uniform (499 distinct) + E1 | 10,000 | 7.40 [6.97, 7.83] | 0.87 |
| uniform matched (375) + E1 | 10,000 | 7.39 [6.88, 7.88] | 0.88 |
| top-K 0.2 + E2 | 10,000 | 1.65 [1.43, 1.89] | 0.56 |
| top-K 0.2 + E3 | 10,000 | 1.90 [1.65, 2.13] | 0.61 |
| uniform (499) + E1 | 50,000 | 8.98 [8.18, 9.77] | 0.82 |
| uniform matched (375) + E1 | 50,000 | 8.82 [7.96, 9.66] | 0.82 |
| top-K 0.2 + E2 | 50,000 | 0.95 [0.85, 1.05] | 0.30 |
| top-K 0.2 + E3 | 50,000 | 0.73 [0.62, 0.89] | 0.59 |

Discovery: matched uniform 0.068 vs guided 1.000. Blind, N=10,000: matched uniform E1 7.34 (under 0.89, discovery 0.050) vs top-K E2 7.46 (0.99, 0.072). Supports: fewer distinct labels barely change uniform's error, so the guided advantage is not a label-count artifact (checked in good and blind cells only).

### B6. Self-normalised E3
`e3_selfnorm` appended to `estimators.py`: S_hat(s) = sum w 1[Y>s] / sum w, same read-off. Test: equals E3 for unit weights. RMSE (under), N=10,000 / 50,000:

| cell | design | E3 | E3 self-norm |
|---|---|---|---|
| good | uniform | 8.89 (0.96) / 10.11 (1.00) | identical |
| good | top-K 0.2 | 1.90 (0.61) / 0.73 (0.59) | 1.88 (0.56) / 0.73 (0.59) |
| good | top-K 0.0 | 1.60 (0.55) / 0.64 (0.70) | 1.71 (0.00) / 0.70 (0.30) |
| good | softmax 0.0 | 3.52 (0.68) / 0.75 (0.70) | 2.55 (0.09) / 1.48 (0.28) |
| blind | top-K 0.2 | 7.49 (0.99) / 6.74 (1.00) | 7.44 (0.99) / 6.74 (1.00) |
| blind | top-K 0.0 | 7.51 (1.00) / 7.03 (1.00) | 4.52 (0.97) / 5.72 (0.99) |

At alpha 0.2 the two agree (sum w near m, ESS about 100). At alpha 0 weights cover only the proxy's top-K support (sum w about 2.5, not 500): E3 then reads a restricted survival, while self-normalising forces total mass 1 and pushes forecasts up. Gains there (blind alpha 0: 7.5 to 4.5) come from over-prediction, not correctness. Neutral for the claim: for the designs it is about (alpha 0.2) unnormalised weighting is not driving the results.

## Overall conclusions

- The repo's code matches the spec on every item checked. Headline claims reproduce: a fresh 500-trial run lies inside the committed numbers' CIs, and the new matched-label comparison, CIs and raw sample all support "good proxy: E2/E3 beat uniform+E1 (RMSE about 1.5 vs 7.6 at N=10,000); blind proxy: no help (under-prediction 0.99)".
- Caveats worth analysing: (1) the unguarded weighted line fit is unstable and relies on the guard, which in the blind case only hides the problem by falling back to E3 (still 99.3 to 100% under-prediction at eps 2e-4, see blowup_repro.txt); (2) a sharp score-proportional naive baseline with unweighted E1 is far stronger than the top-K naive baseline, which weakens "naive proxy-only is bad"; (3) alpha=0 designs have no support outside the proxy top-K, so weighting conventions (E3 vs self-normalised) diverge there and neither is validated; (4) RMSE is dominated by the 9% of uniform trials that find the rare group (overshoot 16 to 24), so RMSE alone flatters a method that is always too low; under-rate and shortfall should be read with it; (5) "too low about 60%" is partly intrinsic: even the full-pool empirical quantile is below Q(N) in 58% (N=10,000) and 68% (N=50,000) of trials.
- Open items: spec's "random E1 mean about 9.7" is not reproduced (10.85 for no-rare trials, 12.90 overall); the stale-code hash risk; per-trial raw data for the full 72-cell grid is only on Unity; confirmatory fresh-seed rerun, Normal/lognormal bulk robustness and theory write-up are still to do; softmax temperature T not tuned; matched-label comparison not run outside the good and blind cells; guard logic is duplicated between `trial.py` and the new test.

## File index (branch `checkin-additions`)

Modified, append-only: `src/tailsim/designs.py`, `src/tailsim/estimators.py`.
New: `scripts/add_cis.py`, `scripts/recompute_headline.py`, `tests/test_softmax_design.py`, `tests/test_blind_weight_blowup.py`, `results/raw_sample/*.parquet`, `checkin_additions/run_extras.py`, `checkin_additions/summarize_extras.py`, `checkin_additions/extras_cell13.parquet`, `checkin_additions/extras_cell21.parquet`, `checkin_additions/extras_tables.md`, `checkin_additions/ci_sample/summary_ci.csv`, `checkin_additions/REPORT.md` (additions only), this file.
