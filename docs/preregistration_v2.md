# Preregistration v2: Wait-Pilot main run

Date: 2026-12-04
Status: final, tagged `prereg-v2`. It replaces v1 (tag `prereg-v1`, `docs/preregistration.md`, not edited). Later changes go under Deviations only.

Disclosure: this version was written after the exploratory branching run on the 100 pilot problems (287 forks, 25 November), so its ban-vs-free estimates were seen. The choices they influenced are the placebo ban-rest arm, the baseline remaining-length covariate, the arm trimming, the secondary analyses on difficulty and dose-response, and the decision not to ban "Actually" (the pilot had only 12 "Actually" forks and a smaller effect for them). The 400 confirmatory problems have not been used for any of these decisions.

## Changes from v1

- The question is framed as the effect of allowing vs banning a marker, not of saying it.
- The primary outcome is total tokens after the fork (log scale). Final-answer accuracy is secondary.
- The primary estimand is the slope of tau on s, adjusting for fork position and for the baseline trace's remaining length (v1 had no covariates).
- The primary banned arm blocks markers from the fork to the end of the trace.
- New placebo ban-rest arm: a matched ordinary word is banned from a nearby position to the end of the trace.
- The one-token and one-sentence ban arms run on a random 25% subset of forks, not on all forks (the pilot found no one-token effect).
- 8 probes per fork (v1 left the number TBD). Probes along branches every 3rd paragraph break.
- Threshold 0.5 confirmed by the pilot batch on 4-probe states; minimum group share 15%, checked again on the main run's 8-probe states with a fixed rule (see Threshold).
- Forks per trace (3) and the "re-check follows" window (300 characters) are stated; they were TBD in v1.
- Ban method fixed: exact token sequences (`--ban-impl ids`), including all "hmm" spellings. A single-m "Hm" is also blocked once the ban starts.
- "Actually" is not banned and is not a fork marker in the main run (decided 2026-12-03; see Settings). The pilot banned it.
- Smallest effect of interest set at 5 percentage points (see below).
- Engine fixed: vLLM 0.34.0.
- Truncated traces count as incorrect.
- Model specification added.
- Pilot batch results added below.

## Question

When a reasoning model is about to say "Wait", how much does allowing it, rather than banning it, change the outcome, and does that depend on whether its current answer is right or wrong?

tau is the effect of the ban. In the free arm the model says a marker only with probability p_wait, and a substitute phrase may take its place, so tau is not the effect of saying the marker itself.

- H1: banning saves more tokens when the current answer is already right than when it is wrong.
- H0: the effect is small and similar in every state.

## Primary estimand

The slope of tau(s) on the state s, using all forks on the full 0-1 range, with total tokens after the fork (log scale) as the outcome, adjusting for fork position (prefix length in tokens) and for the baseline trace's remaining length (tokens left in the original trace after the fork; known before any branching).

- tau(s) = E[Y | ban from the fork to the end of the trace, s] - E[Y | free at the fork, s]
- State s = share of correct answers among 8 forced-answer probes at the fork, measured on the prefix before the marker.
- H1 predicts a negative slope.

## Pre-specified secondary analyses

- Mean tau for three groups: s below 0.5, s equal to 0.5, s above 0.5, each with its fork count and a 95% interval. Headline contrast: below vs above.
- The same contrast restricted to later markers (not the first marker in a trace).
- Specificity check: ban rest (markers) minus placebo ban rest (matched ordinary word), same outcome and slope analysis.
- Final-answer accuracy with the same slope and group analyses. Truncated traces count as incorrect.
- Other outcomes, reported separately: tokens after the first correct answer, whether a re-check follows.
- Interaction of the ban effect with MATH level (difficulty).
- Dose-response of tau over p_wait at the fork.
- Ban windows (one token, next sentence, rest of trace) on the 25% subset, to measure absorption by substitute phrases.
- Effects by marker kind (Wait, Hmm), reported with fork counts.

Everything else is exploratory.

## Threshold

0.5. The pilot batch (4 probes per fork) put 42% of forks below, 2% at and 55% above, so below and above each held at least 15% of forks.

The main run uses 8 probes, so the shares are checked again as the first step of the main run, on the confirmatory forks' 8-probe states and before any branching. The rule is fixed now: the threshold stays 0.5 whatever the shares. If the below or the above group holds fewer than 15% of forks, this is reported, and the group contrasts are treated as descriptive only; the primary estimand (the slope on s) is unaffected.

## Smallest effect of interest

5 percentage points in the relative length cut (share of the remaining trace removed by the ban): between the below-0.5 and above-0.5 groups, and as the change in the fitted cut across s from 0 to 1. Smaller differences are treated as not practically meaningful. A result is reported with its interval, and "no dependence on state" is claimed only if the 95% interval excludes differences of 5 points or more. Otherwise it is reported as inconclusive.

For reference, the pilot's below-minus-above difference was -2.4 points [-7.8, +3.2] on 100 problems. With 400 problems the interval should narrow to roughly half the width (approximate).

## Weighting

Headline: every fork counts equally. Check: average per problem. Both are reported; disagreement is itself reported.

## Settings

- Model: deepseek-ai/DeepSeek-R1-Distill-Llama-8B, BF16, vLLM 0.34.0 (pinned in `requirements-cloud.txt`), A100 80GB
- Sampling: temperature 0.6, top-p 0.95, top_k 0
- Prompt suffix: "Please reason step by step, and put your final answer within \boxed{}."
- Token cap: 16,000. Truncated traces count as incorrect; their length is capped at 16,000; a sensitivity analysis excludes them.
- Problems: MATH-500, levels 1-5, 2 seeds per problem. The 100 pilot problems are an exploratory set; the confirmatory analysis uses the other 400.
- K = 8 continuations per arm per fork, with shared random seeds across arms
- Arms on all forks: free, ban rest, placebo free, placebo ban rest. Arms on a random 25% subset: ban token, ban sentence. A forced-Wait arm is not run.
- Placebo word: a whole ordinary word within 300 tokens of the fork and at least 5 tokens from any marker, whose probability is closest to the marker's.
- Markers: Wait and Hmm (every spelling, including Hmmm), with case and leading-space token variants. "Actually" is not banned and does not define forks: it was discussed on 2026-12-03 and judged less consequential than "Wait" (it is a weaker sign of reflection in the smoke test, and the pilot had only 12 such forks). Its occurrences are still counted in the logs.
- Ban method: exact token sequences passed to vLLM (`--ban-impl ids`), with a greedy ban check at start-up that stops the run if the ban has no effect
- Ban window: baselines have the ban on after the first paragraph break; the primary banned arm blocks markers from the fork to the end of the trace
- Forks per trace: 3 (the first marker plus 2 randomly chosen later markers; markers are Wait and Hmm)
- Probes at the fork: 8, giving s in steps of 0.125. The 287 pilot forks keep their stored 4-probe states.
- Probes along branches: every 3rd paragraph break; they serve only the secondary outcomes (tokens after the first correct answer, recovery).
- "A re-check follows": a marker or substitute phrase appears within 300 characters after the fork
- Timing: every vLLM call is logged to `timing_log.jsonl` next to the output: seconds, prompt tokens (computed and prefix-cache hits), generated tokens, and `processed_tok_per_s`, the speed used for cost estimates.

## Exploratory runs

The branching run (free, ban token, ban rest, and the placebo arms, K = 8) on the 287 forks from the pilot batch is exploratory. Its results are reported as a pilot analysis and do not count toward the confirmatory analysis. Its follow-up analyses (relative length, difficulty, dose-response, marker kind) were chosen after seeing the main results and are listed as secondary analyses above only so that they are tested again on the confirmatory data.

## Pilot batch

Baseline traces and forks: code commit `0e4584d` (recorded as `85a8ddd` in the data files, before the commit-message rewrite; see `docs/commit_id_map.md`). 100 baseline traces (20 per level) and 287 forks. The pilot markers included "Actually" (12 of the 287 forks); the main run does not.

- Accuracy 94%, 1% truncated, mean 3,208 tokens per trace.
- Forks: 121 below (42%), 7 at (2%), 159 above (55%). 256 of 287 have s of exactly 0 or 1.
- 72% of first-marker forks are below the cut against 26% of later ones; 103 of the 121 below-cut forks are in traces that end correct. This is the reason for the position covariate.
- Only 6 of 100 traces end wrong, which is part of the reason tokens, not accuracy, is the primary outcome.

Branching run (exploratory), code commit `eb32b10` (recorded as `2330f90`; see the commit map): 12,056 continuations, no ban leaks, about 7 GPU-hours on one A100 80GB. The rest-of-trace ban shortened continuations by 400 tokens [-499, -310] with accuracy -0.5 points [-1.4, +0.3]. The relative effect did not depend on state (-17.1% below, -14.6% above the cut). A one-token ban did not differ from a placebo word (+49 tokens [-53, +148]). There was no placebo for the rest-of-trace ban, which is why it is added.

## Analysis

- Cluster bootstrap over problems for the primary estimand, 95% intervals.
- Linear mixed model on log tokens and logistic mixed model on accuracy, each with random intercepts for problem and for trace within problem; state s, fork position and baseline remaining length as fixed effects, with their interactions with the ban; shrinkage on per-fork scores.
- Variance of tau across forks compared with the variance expected from sampling noise at K = 8.
- Grading: all boxes in the final section parsed; boxed sets compared order-insensitively for unbracketed comma lists, with ordered pairs keeping their order.

## Deviations

Any later change is added here with its date and reason, and the text above is not edited.

### 2026-12-07, before the confirmatory analysis was run

Written after the main run finished and before any outcome analysis of the 400 confirmatory problems. Up to this point only run-health checks have been looked at: record counts, ban leaks, speed and the threshold report.

1. **Baseline ban window (wording).** Under Settings, the Ban window line says the baselines have the ban on after the first paragraph break. This is wrong. The baselines were generated free, with no ban, as in the pilot: forks are the marker positions in these free traces, so a ban would leave none. The code (`run_baseline` in `waitpilot/cloud_generate.py`, commit `a740289`) passes no ban, and the records contain markers throughout. The data are as intended. Only the sentence is wrong.
2. **Run speed.** A vLLM engine left over from an aborted smoke test held about 57 GB of GPU memory from the start of the run until 2026-12-04 around 11:20 UTC. The baselines, forks, placebo forks and the first 2,560 branch continuations therefore ran with about 7 GB of KV cache rather than about 57 GB. This changed speed only. Each request carries its own fixed sampling seed, and the settings did not change.
3. **Branch chunk size.** After the stale engine was removed, the branch step was resumed with `--chunk 2048` (previously 512). The chunk size only sets how many requests go to vLLM at once. The step resumed from the existing file, and no record was re-run or dropped. Batch size can change floating-point rounding inside vLLM, so continuations are reproducible per request only up to that rounding. This was already true before the change.
4. **Code version.** All main-run records carry code version `a740289` (prereg-v2 code plus a fix to an import in the smoke test that does not touch generation or analysis) and ban version `v3`.

### 2026-12-14, after the confirmatory analysis

Recorded after the confirmatory analysis had run. Neither item changes a reported estimate.

5. **Mixed-model rerun.** The logistic mixed model ran out of memory in the confirmatory run. Section 14 of the analysis was rerun on its own with the same code and inputs, with the text fields dropped from memory. The linear mixed model gave an identical result. The logistic fit did not converge and is not reported; accuracy rests on the cluster bootstrap.
6. **Timing of the 2026-12-07 note.** The deviations above were written before the analysis ran (about 03:00 UTC; the analysis started at 03:36 UTC) but committed after it (04:05 UTC).
