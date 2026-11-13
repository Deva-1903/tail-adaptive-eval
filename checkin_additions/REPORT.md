# Check-in additions: report

Branch `checkin-additions` (not pushed, nothing committed, no Unity jobs). Existing results, configs, estimator logic and design logic are unchanged: `git diff` shows 41 added lines in `src/tailsim/designs.py` and `src/tailsim/estimators.py`, no deletions. Tests: 31 passed before, 38 pass after (31 original plus 7 new). Env: conda prefix env outside the repo.

Headline claim under test: with a good proxy, E2 and E3 beat uniform+E1; a blind proxy gives no help.

Setting for the tables below: sep mixture, eps 2e-4, sigma_z 3, m 500, k 10, main-run seeds. Good proxy = cell 13 (detect 1.0), blind = cell 21 (detect 0.0), half = cell 17 (detect 0.5).

## 1. Confidence intervals

- **Added:** `scripts/add_cis.py`. Reads per-trial parquet, writes `summary_ci.csv` with bootstrap 95% CI on RMSE (B=2000, resample trials) and Wilson 95% CI on under-prediction and discovery (uses the existing `wilson()` from `metrics.py`). Fails loudly on any non-finite error.
- **Tested** on the fresh 200-trial raw sample (item 2). Output: `checkin_additions/ci_sample/summary_ci.csv` (174 rows).
- **Key numbers** (good proxy, 200 trials, N=10,000):

| method | RMSE [95% CI] | under [Wilson] | discovery [Wilson] |
|---|---|---|---|
| uniform + E1 | 7.71 [6.96, 8.44] | 0.835 [0.777, 0.880] | 0.115 [0.078, 0.167] |
| top-K 0.2 + E2 | 1.76 [1.39, 2.13] | 0.610 [0.541, 0.675] | 1.000 [0.981, 1.000] |
| top-K 0.2 + E3 | 2.06 [1.64, 2.46] | 0.655 [0.587, 0.717] | 1.000 [0.981, 1.000] |

- **Effect on claim:** supports. The RMSE intervals for E2 and E3 do not overlap uniform+E1.

## 2. Raw sample

- **Added:** `results/raw_sample/cell013_chunk00.parquet`, `cell017_chunk00.parquet`, `cell021_chunk00.parquet` (200 trials each, existing `run_cell.py` with `--trials 200`; 936 KB total; not under `results/raw/` so no force-add was needed). `scripts/recompute_headline.py` rebuilds the headline table from only these files.
- **Choice made:** the "three headline cells" are good, half and blind proxy (sigma 3, eps 2e-4); the blind case is the third, there is no separate fourth.
- **Key numbers** (200 trials, so wider than the 2000-trial README table):

| proxy | N | uniform+E1 RMSE (under) | top-K 0.2 + E2 | top-K 0.2 + E3 | discovery uniform / guided |
|---|---|---|---|---|---|
| good | 10,000 | 7.71 (0.83) | 1.76 (0.61) | 2.06 (0.66) | 0.115 / 1.000 |
| good | 50,000 | 9.68 (0.81) | 0.94 (0.33) | 0.86 (0.61) | 0.115 / 1.000 |
| half | 10,000 | 7.02 (0.88) | 4.22 (0.90) | 4.68 (0.93) | 0.075 / 1.000 |
| half | 50,000 | 8.44 (0.81) | 1.55 (0.26) | 1.13 (0.82) | 0.075 / 1.000 |
| blind | 10,000 | 7.39 (0.86) | 7.38 (0.99) | 7.44 (0.99) | 0.080 / 0.065 |
| blind | 50,000 | 9.08 (0.80) | 6.21 (1.00) | 6.68 (0.99) | 0.080 / 0.065 |

- **Effect on claim:** supports both halves. Good proxy: large RMSE gain. Blind proxy: same RMSE at N=10,000, under-prediction rises from 0.86 to 0.99, discovery does not improve (0.065 vs 0.080).

## 3. Regression test for the blind blow-up

- **Added:** `tests/test_blind_weight_blowup.py` (2 tests). Sample of m=500 distinct draws; top 10 scores `[15.91, 11.56, 9.04, ...]` with weights `[5.0, 0.01 x 9]`, rest at 0.0125.
- **Asserts:** unguarded `e2_raw` forecast is more than 10 fit-window widths (in score) above the top score and `extrap_ratio` > 10 at both N; `e2_unstable` fires with the config thresholds (0.2, 5.0), the fallback to E3 is finite and lies within the sampled score range. Both pass.
- **Note:** the guard rule lives inline in `trial.py` (no function wraps "E2 with fallback"), so the test reproduces that two-line rule rather than calling a shared function. If `trial.py` changes, this test will not notice. A small `e2_guarded()` helper would fix that (not applied).
- **Effect on claim:** neutral to supportive. It locks in the guard that makes the blind-proxy E2 numbers finite.

## 4. Score-proportional baseline

- **Added:** `SoftmaxDesign`, `softmax_q`, `draw_softmax` appended to `designs.py` (existing designs untouched; `trial.py` not changed, so it is run from `checkin_additions/run_extras.py`). q = alpha/n + (1 - alpha) softmax(z/T), T=1 by default. `tests/test_softmax_design.py`: q sums to 1, recorded q equals q[idx], weights equal 1/(n q), max weight <= 1/alpha when alpha > 0.
- **Ran** in cell 13 and cell 21, 500 paired trials, T=1, alpha 0 and 0.2. Good proxy (cell 13), N=10,000:

| design | est | RMSE [95% CI] | under | discovery | ESS | distinct tasks |
|---|---|---|---|---|---|---|
| softmax a=0 | E1 | 2.89 [2.68, 3.11] | 0.00 | 1.000 | 5 | 22 |
| softmax a=0 | E2 | 3.47 [3.02, 3.91] | 0.67 | 1.000 | 5 | 22 |
| softmax a=0 | E3 | 3.52 [3.08, 3.93] | 0.68 | 1.000 | 5 | 22 |
| softmax a=0.2 | E1 | 2.93 [2.71, 3.14] | 0.00 | 1.000 | 101 | 119 |
| softmax a=0.2 | E2 | 4.03 [3.62, 4.41] | 0.67 | 1.000 | 101 | 119 |
| softmax a=0.2 | E3 | 4.19 [3.81, 4.56] | 0.70 | 1.000 | 101 | 119 |
| top-K 0.2 (reference) | E2 | 1.65 [1.43, 1.89] | 0.56 | 1.000 | 100 | 375 |

At N=50,000: softmax a=0 E1 2.55, E3 0.75, E2 0.81 (E1 under 0.16); top-K 0.2 E2 0.95, E3 0.73.
Blind proxy (cell 21), N=10,000: softmax a=0 E1 4.70 (under 0.76, discovery 0.032), E2 7.65 (0.99); softmax a=0.2 E1 4.61, E2 7.65 (0.98), discovery 0.056.

- **Observations:** at T=1 the softmax is extremely sharp (about 22 distinct tasks, ESS 5 at alpha=0). It discovers the rare group as reliably as top-K with a good proxy, and unweighted E1 has lower RMSE (2.89 vs 8.37 for top-K alpha=0.2 at N=10,000). However, E1 returns the sample maximum in **61.2% of the 500 trials** at alpha=0 (59.6% at alpha=0.2): all top 10 draw scores are identical, so its inverse-OLS line is undefined. The regenerated [extras table](extras_tables.md) records this as `degenerate_rate`. These RMSEs therefore summarize a mixture of fitted forecasts and sample-maximum fallbacks; they do not establish the accuracy of the fitted line alone. Weighted E2 and E3 are worse than top-K at N=10,000 in this sharply concentrated setting. T was not tuned, only the default was run.
- **Effect on claim:** supports with a caveat. Weighting still helps at N=50,000 and the blind proxy still fails to improve rare-group discovery, but at N=10,000 softmax alpha=0 + E1, including its fallback (RMSE 2.89), is a stronger naive baseline than top-K alpha=0 + E1 (5.84) and narrows the gap to top-K alpha=0.2 + E2 (1.65). The check-in should report both the competitive error and the frequent fallback.

## 5. Equal distinct-label comparison

- **Added:** `uniform_matched` in `checkin_additions/run_extras.py`. Per trial it takes the number of distinct tasks d that guided top-K 0.2 got (mean 375), then continues the uniform draws (the shared u first, then extra uniforms from a separate seeded stream) until it holds exactly d distinct tasks. E1 and E3 use m = d draws, unit weights.
- **Result** (500 trials, good proxy, 375 distinct tasks each):

| method | N | RMSE [95% CI] | under |
|---|---|---|---|
| uniform (499 distinct) + E1 | 10,000 | 7.40 [6.97, 7.83] | 0.87 |
| uniform matched (375) + E1 | 10,000 | 7.39 [6.88, 7.88] | 0.88 |
| top-K 0.2 + E2 | 10,000 | 1.65 [1.43, 1.89] | 0.56 |
| top-K 0.2 + E3 | 10,000 | 1.90 [1.65, 2.13] | 0.61 |
| uniform (499) + E1 | 50,000 | 8.98 [8.18, 9.77] | 0.82 |
| uniform matched (375) + E1 | 50,000 | 8.82 [7.96, 9.66] | 0.82 |
| top-K 0.2 + E2 | 50,000 | 0.95 [0.85, 1.05] | 0.30 |
| top-K 0.2 + E3 | 50,000 | 0.73 [0.62, 0.89] | 0.59 |

Discovery: matched uniform 0.068 vs guided 1.000. Blind (cell 21), N=10,000: matched uniform E1 7.34 (under 0.89, discovery 0.050) vs top-K E2 7.46 (0.99, 0.072).

- **Effect on claim:** supports. Giving uniform fewer distinct labels barely changes its error (7.40 to 7.39), so the guided advantage is not a label-count artifact. The fairness concern in the README is answered for the good-proxy cell. Not run for other cells.

## 6. Self-normalised E3

- **Added:** `e3_selfnorm` appended to `estimators.py` (E3 unchanged). S_hat(s) = sum w 1[Y > s] / sum w. Test: equals E3 when all weights are 1. Compared in the same 500-trial runs.
- **Result**, N=10,000 and N=50,000, RMSE (under):

| cell | design | E3 | E3 self-norm |
|---|---|---|---|
| good | uniform | 8.89 (0.96) / 10.11 (1.00) | 8.89 (0.96) / 10.11 (1.00) |
| good | top-K 0.2 | 1.90 (0.61) / 0.73 (0.59) | 1.88 (0.56) / 0.73 (0.59) |
| good | top-K 0.0 | 1.60 (0.55) / 0.64 (0.70) | 1.71 (0.00) / 0.70 (0.30) |
| good | softmax 0.0 | 3.52 (0.68) / 0.75 (0.70) | 2.55 (0.09) / 1.48 (0.28) |
| blind | top-K 0.2 | 7.49 (0.99) / 6.74 (1.00) | 7.44 (0.99) / 6.74 (1.00) |
| blind | top-K 0.0 | 7.51 (1.00) / 7.03 (1.00) | 4.52 (0.97) / 5.72 (0.99) |

- **Observations:** with alpha=0.2 the two are almost identical (sum w is near m on average, ESS 100). They differ at alpha=0, where weights cover only the proxy's top-K support: sum w is about 2.5 not 500, so E3 reads a restricted survival while the self-normalised version forces total mass 1. That makes self-norm look better in a few blind alpha=0 cells (RMSE 4.5 vs 7.5) only because it pushes forecasts up, and it flips the under-rate in the good alpha=0 cell (0.55 to 0.00 at N=10,000) toward over-prediction. Neither is evidence of correctness, since alpha=0 has no importance-sampling guarantee for tasks outside the top-K.
- **Effect on claim:** neutral. In the designs the claim is about (alpha 0.2), E3 and self-normalised E3 agree, so the unnormalised weighting is not driving the result. Blind alpha=0 differences should not be read as an improvement.

## Overall

All six items support the headline claim (good proxy: E2 and E3 beat uniform+E1, with intervals that do not overlap and with matched labels; blind proxy: no help, under-prediction 0.99), with one caveat from item 4: softmax alpha=0 + E1 is much stronger at N=10,000 (RMSE 2.89) than the top-K naive baseline, but uses its sample-maximum fallback in 61.2% of trials. This is a competitive baseline result with frequent fallback, not evidence that its inverse-OLS fit is reliably accurate.

## Failed or skipped

- Nothing failed. All 38 tests pass; no non-finite forecasts in any new run (asserted).
- Skipped: committing the changes, pushing, any Unity run, tuning the softmax temperature T (only T=1), matched-label comparison outside the good and blind cells, a shared `e2_guarded()` helper (the new test mirrors the guard inline), confidence intervals for the full 72-cell main grid (raw data is on Unity, not here; run `scripts/add_cis.py` on `results/raw/main` there).
- `trial.py` was left unchanged on purpose, so the new design, matched baseline and E3 self-norm are evaluated in `checkin_additions/run_extras.py`, not in the main runner or aggregates.

## Files

- Modified (append only): `src/tailsim/designs.py`, `src/tailsim/estimators.py`
- New: `scripts/add_cis.py`, `scripts/recompute_headline.py`, `tests/test_softmax_design.py`, `tests/test_blind_weight_blowup.py`, `results/raw_sample/*.parquet`, `checkin_additions/run_extras.py`, `checkin_additions/summarize_extras.py`, `checkin_additions/extras_cell13.parquet`, `checkin_additions/extras_cell21.parquet`, `checkin_additions/extras_tables.md`, `checkin_additions/ci_sample/summary_ci.csv`, this report
