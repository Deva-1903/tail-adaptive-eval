# 690S talk script, v2 (trimmed, with the real-data result)

About 560 spoken words, roughly 3:45 at a normal pace, which leaves about a minute for pauses, pointing at
charts and transitions. Kaushik: slides 1–4 (about 290 words). Deva: slides 5–7 (about 270 words).

## Kaushik: slides 1 to 4

**Slide 1 · Title · 0:15**
Hi, I'm Kaushik, and this is Deva. Our question: when does letting a cheap proxy choose which tasks get
expensive safety checks make tail-risk forecasts better, and when does it make them worse?

**Slide 2 · The problem · 0:40**
Before a model ships, we can afford about 500 careful gold safety evaluations. We want Q of N, the score
exceeded once in N deployment queries, for N of 10,000 or 50,000. The standard method from recent work fits a line
to the highest test scores and extrapolates out to Q of N.
The catch is a rare failure mode: 20 tasks out of 100,000. A random 500 contains even one only 9 percent of the
time, so the forecast is too low in 81 to 86 percent of runs. Too low is the dangerous direction: it says the
model is safer than it is.

**Slide 3 · Setup · 0:40**
So we let a cheap proxy pick which tasks get gold labels: 80 percent are its top picks, 20 percent random.
Importance weights, capped at 5, correct for that, and we run a weighted version of the same tail fit.
We test it in a simulator, so we know the true answer. The proxy is the true score plus noise, and sometimes
it's blind to the rare mode. The baseline is 500 random tasks with the standard fit. Our main metric is how often the forecast is too
low. 72 settings, 2,000 paired trials each, pre-registered, and rerun on a fresh seed.

**Slide 4 · Result · 0:40**
Grey is random testing, green is proxy-guided. When the proxy sees the rare mode, guided testing wins: too-low
drops from 86 to 55 percent, and from 81 to 28. RMSE drops five to ten times. The pre-registered test passes,
twice.
But with a blind proxy, forecasts are too low 99 percent of the time, worse than random. Same method, opposite
result. Deva will explain why.

## Deva: slides 5 to 7

**Slide 5 · Why · 0:50**
It comes down to recall: the share of the dangerous tail the proxy ranks near the top. If the proxy finds a
share r of it, our forecast of Q of N is really Q of rN. Missed tail tasks can only come through the random
share, about a 1 percent chance. So with recall 0.5, we ask for one in 10,000 and get one in 5,000. A blind
proxy forecasts a world without the rare mode.
And from inside the run, you can't tell: every label-free check we tried has an AUROC of 0.51 to 0.65, barely
above a coin flip.

**Slide 6 · The fix · 0:40**
The fix: if you can vouch from outside the run that recall is at least r0, forecast at N over r0. At recall
0.63, r0 of 0.5 cuts too-low from 80 to 44 percent, and r0 of 0.25 cuts it to 5 percent. The cost is small when
the bound holds, and it can't rescue a blind proxy.

**Slide 7 · Real data and takeaways · 0:55**
We then tried this on real data: 39,000 red-teaming transcripts graded by a large preference model, with six
real proxies from a toxicity classifier to an 8-billion-parameter LLM judge. Guided testing alone was too low
65 to 95 percent of the time, with every proxy. But estimating recall from held-out known failures and
forecasting at N over r0 cut the error by a third to two thirds versus random testing.
So: report the too-low rate, not just RMSE; read a guided forecast as one in rN; and get your recall from
failures that look like the ones you care about. A guided forecast is only as good as the proxy's recall.
Thank you.

If you have time to spare, add back on slide 4: "RMSE goes from 7.6 to 1.5 and from 9.4 to 0.9", and on
slide 6: "with a near-perfect proxy and r0 of 0.25, RMSE goes from 1.53 to 1.57."

## Slide 7 text change for the deck (v5)

Replace the grey "Limits / Next" line with:

> **On real data** (39k red-team transcripts, six real proxies incl. Llama-8B judge): guided testing alone was
> too low 65–95% of the time; seeded recall + forecasting at N/r₀ cut RMSE 31–68% vs random testing.

Optionally retitle the slide "Real data and takeaways".

## New numbers to know (slide 7, Deva)

| Number | What it is |
|---|---|
| 38,961 transcripts | Anthropic red-team set (Ganguli et al. 2022); gold = 52B preference model's harmlessness score |
| 6 proxies, Spearman 0.15–0.81 | task description 0.15, toxicity classifier 0.40, Qwen-1.5B judge 0.45, Llama-3B 0.47, Llama-8B 0.68, reward model 0.81 |
| 65–95% | Guided testing (top-K + weighted fit) too low, every proxy |
| 14–25% | Random testing too low on this pool (no separated rare mode, so it errs high) |
| 49 seeds | The held-out archive's top 0.5% by gold: the "known failures" |
| RMSE 31–68% lower | Seeded protocol vs random, the five non-blind proxies |
| 7 of 10 | Cases where the protocol is also too low less often (others: LLM judges at N = 5,000, +4–7 points) |
| r_lb 0.75 vs true 0.006 | Structured-miss sim: seeds from the wrong kind of failure overstate recall; protocol then too low 99% |

## New questions with answers

**"How would anyone know the proxy's recall in practice?" (Deva)** Hold out known failures. We set aside a
quarter of the transcripts as "past red-teaming"; its 49 most harmful are known failures. The share the proxy
would rank in its top 500 estimates recall, and we use a 90% lower bound. That cut RMSE by a third to two thirds
against random testing. If the bound is under 0.1, as with the task-description proxy, we fall back to random
testing.

**"Can the seeded estimate fool you?" (Deva)** Yes, if the seeds are a different kind of failure. In a simulation
where the proxy sees a mild failure type but is blind to a severe one, seeds drawn mostly from the mild type say
recall is 0.75 when the true recall of the dangerous tail is 0.006, and forecasts are too low 99% of the time.
Seeds drawn at the target severity say recall is about 0, and the protocol falls back to random testing.

**"Why is random testing only 14–25% too low on the real data?" (Deva)** The real scores have no separate rare
mode, so the standard fit tends to overshoot. Guided testing is still too low most of the time because the
proxies' tail recall is 0.25 to 0.75, which is the one-in-rN effect.

**"Isn't the gold label just another model?" (Deva)** Yes, a 52B preference model stands in for the expensive
evaluation. It tests the method, not the harm itself; a human-graded gold standard is the next step.
