# Robustness to job-length prediction error

**Question.** In practice a scheduler only has estimates of job lengths. Does the online MILP keep
its advantage over shortest-job-first (SJF) when both rules plan with the *same* imperfect estimates?

**Short answer.** Yes, when the cluster is congested. With 1 machine, the online MILP beat SJF in all 45
noisy trials, by 8–28% on average depending on the scenario and noise level. With the real predictor it
was 3–22% faster. Under mild congestion (2 machines), prediction quality matters more than
optimization: with the real predictor, SJF was 2–4% faster.

## Setup

**Controller** (`src/online.jl`). The scheduler sees only an estimate of each job's length. Jobs run
for their true length, which is revealed only when they finish. The time-indexed MILP
(`src/milp.jl`, 1-minute slots) is re-solved at three kinds of event:

- **arrival:** a job is submitted;
- **completion:** a job finishes, possibly earlier than expected, freeing capacity;
- **overrun:** a running job passes its estimated end. Its remaining time is re-estimated as
  max(1 slot, 0.5 × time already run).

Each re-solve plans on a grid starting at the current moment. Running jobs stay fixed on their
machines, and waiting jobs can be rescheduled. No future arrival is ever used (a test checks this).

**Estimates** (`scripts/make_estimates.py`):

- `true`: exact lengths (σ = 0).
- Log-normal noise: estimate = true × exp(σZ) with Z ~ N(0, 1). We use σ ∈ {0.25, 0.5, 1.0}, with 5
  independent draws per level. A typical estimate is off by a factor of about 1.2, 1.4 and 2.
- `predictor`: the notebook's leakage-free predictor, i.e. the median length of past jobs with the
  same group, role and request. Its measured log-error sd is 0.93–0.95.

**Baselines,** evaluated in continuous time with true lengths:

- FIFO with backfilling;
- SJF using the *same* estimates as the MILP, so both rules have identical information;
- the offline MILP with true lengths and future arrivals, as a reference.

Every schedule is re-validated by the independent capacity sweep in `src/simulator.py`.

**Instances.** The three pilot windows (76–81 jobs) on 1 and 2 machines (2 GPUs each). That makes 102
runs, plus 24 runs for the shrinkage variant and 56 for the safety-margin (padding) variant. Gurobi had
a 10 s limit per re-solve.

## Results

![Mean completion time vs prediction error](../figures/robustness.png)

Mean completion time from submission, in minutes. Noisy rows average 5 draws. "Wins" counts the draws in
which the online MILP beat SJF.

| Case | Estimates | FIFO | SJF (same est.) | Online MILP | vs SJF | Wins |
|---|---|---|---|---|---|---|
| Higher load, 1 machine | true | 60.3 | 54.4 | 39.9 | −27% | 1/1 |
| | σ = 0.5 | | 55.1 | 42.9 | −22% | 5/5 |
| | σ = 1.0 | | 56.0 | 46.0 | −18% | 5/5 |
| | predictor | | 56.5 | 47.9 | −15% | 1/1 |
| Lighter load, 1 machine | true | 22.6 | 22.2 | 19.1 | −14% | 1/1 |
| | σ = 1.0 | | 22.5 | 20.2 | −10% | 5/5 |
| | predictor | | 23.2 | 22.5 | −3% | 1/1 |
| Compressed 10×, 1 machine | true | 92.3 | 69.6 | 48.5 | −30% | 1/1 |
| | σ = 0.5 | | 70.4 | 54.0 | −23% | 5/5 |
| | σ = 1.0 | | 71.7 | 59.2 | −18% | 5/5 |
| | predictor | | 71.4 | 55.8 | −22% | 1/1 |
| Compressed 10×, 2 machines | true | 40.0 | 37.0 | 30.7 | −17% | 1/1 |
| | σ = 1.0 | | 36.6 | 34.3 | −6% | 4/5 |
| | predictor | | 32.8 | 34.2 | +4% | 0/1 |
| Higher load, 2 machines | true | 25.4 | 24.1 | 23.6 | −2% | 1/1 |
| | σ = 1.0 | | 24.2 | 24.2 | 0% | 3/5 |
| | predictor | | 24.3 | 24.8 | +2% | 0/1 |
| Lighter load, 2 machines | any | 15.0 | 15.0 | 15.0 | 0% | no queueing |

The full table is in `results/robust_summary.csv`, and per-run results are in `results/robust_runs.csv`.

### 1. Under congestion, re-planning makes the MILP robust to prediction error
On 1 machine, the online MILP's gain over SJF shrinks as the noise grows, from 14–30% with true lengths
to 10–18% at σ = 1.0. It still won all 45 noisy trials. SJF commits to an order based on the estimates
and never revisits it. The MILP's mistakes last only until the truth is revealed: a job that finishes
early or runs over triggers an immediate re-plan.

### 2. Re-planning at completions also removes the slot-rounding loss
With true lengths, this controller beats the team's arrival-only rolling horizon by 4–16%. For example,
on the higher-load window with 1 machine it gets 39.9 vs 47.3 minutes.

The arrival-only version rounds every job up to whole slots, and on a busy machine those rounding gaps
add up along the queue. Re-solving from the actual current time at each completion resets the grid.

The offline MILP knows true lengths and future arrivals, and its schedule is run in continuous time with
each job started as early as its planned machine and order allow. On the four congested instances
(1 machine, and compressed with 2 machines) the online controller keeps 65–84% of the offline MILP's
gain over SJF. On higher load with 2 machines it is even 2% faster than the offline MILP (23.6 vs 24.0
minutes). This is not a contradiction: the offline MILP is optimal only on the 1-minute grid, so in
continuous time it is a reference point, not a strict bound.

### 3. Under mild congestion, predictor quality decides
On 2 machines, the gains are small, and with the real predictor SJF wins by 2–4%. The online MILP never did worse than FIFO
in any run.

### 4. The real predictor is worse than its average error suggests
Its log-error sd (0.93–0.95) is close to the σ = 1.0 noise. Yet the MILP with the real predictor often
does worse than with that synthetic noise: 47.9 vs 46.0 on the higher-load window and 22.5 vs 20.2 on the
lighter one, both on 1 machine. Two features explain this:

- **Ties.** It outputs only 14–22 distinct values for 76–81 jobs, so many jobs look identical.
- **Concentrated, biased errors.** About 60% of jobs match a past group, and their estimates are good
  (log-error sd 0.24–0.29). The other ~40% fall back to a per-role median, and those estimates are poor.
  On the higher-load window they overestimate by a factor of about 6 on average (mean log error 1.79).

### 5. Uniform hedging does not help
We tested shrinkage as a simple robustness knob: each estimate is pulled halfway toward the geometric
mean (`--shrink 0.5`). It made the MILP worse in 20 of 24 runs, by up to 23%, and helped by at most 4%.
With the real predictor on the higher-load window, it erased the whole gain over SJF (56.5 vs 56.5).

The estimates are noisy but informative, and blurring all of them throws that information away.
Finding 4 suggests targeting the hedging instead: trust estimates that have a group match, and treat
the fallback ones as uncertain. One option is a robust or chance-constrained formulation on only those
jobs. This is future work. Details are in `results/robust_shrink.csv`.

### 6. A safety margin protects against the wrong error
A common hedge is to plan with padded estimates, est × (1 + α), so that jobs rarely run past their plan.
We tested α ∈ {0.5, 1.0} in two forms (`--pad`), on the congested cases (all 1-machine windows and
compressed 2-machine). SJF always used the same padded estimates.

| Case (real predictor) | No margin | Fallback jobs +50% | +100% | All jobs +50% | +100% |
|---|---|---|---|---|---|
| Higher load, 1 machine | **47.9** | 54.1 | 54.0 | 48.1 | 49.5 |
| Lighter load, 1 machine | 22.5 | 23.2 | 22.3 | **21.7** | 21.8 |
| Compressed 10×, 1 machine | **55.8** | 65.3 | 64.3 | 55.9 | 60.6 |
| Compressed 10×, 2 machines | 34.2 | 37.2 | 38.1 | 34.4 | **34.2** |

- **Targeted padding hurts.** Padding only the unreliable fallback estimates made the MILP 9–17% slower
  on the three congested windows. Those estimates already *overestimate* (finding 4), so the margin
  pushes the error further in the direction it was already wrong, and the affected jobs are queued
  even later. Only the lighter window, where the fallback bias is small, was neutral (+3% / −1%).
- **Uniform padding with the real predictor is neutral to harmful:** from −3% to +9%.
- **Uniform padding with median-unbiased synthetic noise (σ = 1.0) helps a little:** it was faster in 28 of
  40 runs, by 2.5% on average, and by 4–5% on the compressed scenario. Scaling every estimate does not
  change SJF's order, so this gain is specific to the re-planning controller. A likely reason is that
  padded jobs overrun less often (re-plans fell from about 200 to 165–180 per run), so the controller
  relies less on its crude overrun guess (remaining = 0.5 × elapsed). We did not isolate this mechanism.

The lesson is that a margin is not free insurance. For mean completion time, a job that runs over is
cheap here, because the overrun triggers an immediate re-plan. What costs time is *ordering* jobs wrongly,
and a margin on biased estimates makes the order worse. The predictor's fallback estimates need a bias
correction (shortening), not padding. Padding also made the MILP harder: 17% of padded re-solves hit
the 10 s limit, against 3% without padding. Details are in `results/robust_pad.csv`.

### 7. Solve times
Without padding (126 runs, 21,244 re-solves), the median solve took 0.018 s and 97% were proven
optimal; the rest stopped at the 10 s limit with a feasible plan. With padding (56 runs, 9,429
re-solves), 17% stopped at the limit (finding 6). Over all 30,673 re-solves, 93% were proven optimal.

In three runs, single solves took about 15 minutes (up to 907 s) despite the 10 s limit: compressed with
2 machines at σ = 1.0, and two shrinkage runs on higher load with 1 machine. Nearly identical lengths of
about 900 s point to the laptop sleeping mid-solve rather than to Gurobi, since the time limit counts
wall-clock time; we did not re-run them. If such stalls were real, a deployed scheduler would need a
fallback, such as keeping the previous plan.

## Caveats

- **Small and unrepresentative sample.** These are small instances (≤ 81 jobs, ≤ 2 machines), one
  2-hour window per scenario. The compressed scenario is synthetic. Treat the percentages as indicative.
- **Idealized noise.** The synthetic noise is median-unbiased (on average it overestimates,
  by a factor of about 1.65 at σ = 1.0) and independent across jobs. Real errors are
  correlated and biased (finding 4).
- **Assumed rules.** The overrun rule (remaining = 0.5 × elapsed) and the 1-minute slots were fixed in
  advance, not tuned.
