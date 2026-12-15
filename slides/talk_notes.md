# Speaker notes: 5-minute talk (`talk.pdf`)

About 700 words, roughly 5:00 at a normal pace. Suggested split: Deva slides 1–4, Kaushik slides 5–7.

## 1. Title (Deva, 10 s)
We're Deva and Kaushik. Our project asks when a cheap proxy can help forecast rare, dangerous failures of an AI system.

## 2. Rare failures hide from small test sets (Deva, 45 s)
Before deployment, you can only afford a few hundred expensive "gold" safety evaluations, but you want the one-in-ten-thousand worst case at deployment. Jones et al. forecast this by fitting the top scores and extrapolating. The trouble is a rare failure mode, here about 20 tasks in 100,000. A random sample of 500 contains it only 9% of the time, so in most runs the fit only sees ordinary tasks, and the forecast is too low 81 to 86% of the time. For safety, too low is the dangerous direction. So we asked: if a cheap proxy, like a classifier or an LLM judge, chooses which tasks get gold labels, and importance weights correct for that choice, when does it help, and when does it backfire?

## 3. Our method (Deva, 45 s)
We spend 80% of the 500 gold labels on the proxy's top-ranked tasks and keep 20% random. The random share means every task can still be drawn, and it caps each weight at 5. We then refit the Jones extrapolator with those weights. To score forecasts we need the true answer, so we built a simulator: ordinary tasks plus a rare mode, and a proxy that is the true score plus noise, which may even be blind to the rare mode. The main metric is how often the forecast is too low. We ran 72 settings with 2,000 paired trials each, with a pre-registered test, and reran everything on a fresh seed.

## 4. Results (Deva, 45 s)
Grey is random testing, red is our proxy-guided method, and the dashed line is what you'd get with all 100,000 labels. With a proxy that sees the rare tasks, the too-low rate drops from 86 to 55%, and from 81 to 28% at the larger target, and the error falls five- to tenfold. The pre-registered test passes all four comparisons, on both seeds. But look at the blind proxy: the forecast is too low in 99% of runs, worse than random. Kaushik will explain why.

## 5. Why: recall sets what you forecast (Kaushik, 50 s)
The key quantity is the proxy's recall r: the share of the dangerous tail it ranks in its top set. Tasks the proxy misses can only be reached through the 20% random share, and with 100 random draws the chance of hitting one is about 1%. So almost always, the weighted sample holds only a fraction r of the tail, and the forecast estimates the one-in-rN level instead of one-in-N. With recall 0.5, you ask for one-in-ten-thousand and get one-in-five-thousand. A blind proxy forecasts a world without the rare mode. Worse, the evaluator can't tell: weights and fit diagnostics look identical, and every label-free signal we tried is close to chance.

## 6. A usable fix (Kaushik, 45 s)
The same result suggests a fix. If you can vouch that recall is at least r-zero, forecast at N over r-zero. Each curve is one choice of r-zero, and it should work to the right of its dotted line. At recall 0.63, setting r-zero to 0.5 cuts the too-low rate from 80 to 44%, and 0.25 brings it to 5%. Being cautious is cheap: with a perfect proxy, r-zero of 0.25 barely changes the error. It can't fix an overstated r-zero or a blind proxy. This part was exploratory, not pre-registered.

## 7. Takeaways (Kaushik, 35 s)
Three takeaways for evaluators. First, report the too-low rate, not only RMSE: a blind proxy can win on RMSE while being too low 99% of the time. Second, read a guided forecast as one-in-rN, and bound recall from outside the run, for example with seeded known failures. Third, more random budget doesn't fix it: even at 50% random, forecasts are still too low 95 to 99% of the time. We also checked this on real data: 38,961 red-teaming transcripts graded by a large preference model, with six real proxies from a toxicity classifier to an 8-billion-parameter LLM judge. Guided testing alone was too low 65 to 95% of the time with every proxy, and estimating recall from seeded known failures and forecasting at N over r-zero cut the error by a third to two thirds against random testing. Thank you, we're happy to take questions.

## Likely questions
- **Why is the full-pool benchmark too low 57–69% of the time?** It reads the empirical quantile off all 100,000 gold scores. That is the best a finite pool can do, and in this setting it still lands below the true value more often than not, so 57–69% is the reference level, not 0%.
- **Why not just use the proxy without weights?** It overshoots badly: RMSE 6–18, because the fit treats the proxy's top tasks as if they were a random sample.
- **Does this depend on top-K?** No. A weighted softmax design behaves the same (RMSE 1.39 and 0.56 with a good proxy; 94–95% too low with a blind one).
- **How would you get r0 in practice?** Seed known failures into the pool and check how many the proxy ranks in its top set; the rule needs only a lower bound.
- **How did you get recall on real data without labels?** We held out a quarter of the transcripts as "past red-teaming"; its 49 most harmful are known failures. The share the proxy ranks in its top 500 estimates recall, and we use a 90% lower bound. It only works if the seeds look like the failures that matter: in a simulation where the seeds are mostly a milder failure type, the bound says 0.75 while the true tail recall is 0.006, and forecasts are too low 99% of the time.
