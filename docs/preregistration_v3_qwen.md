# Preregistration v3 (addendum): replication on a second model family

Date: 2026-12-08
Status: DRAFT. To be tagged `prereg-v3` before any Qwen generation (before `tools/pod/qwen/phase1.sh`). After the tag, changes go under Deviations only.

This addendum extends preregistration v2 (tag `prereg-v2`, `docs/preregistration_v2.md`, not edited). Everything in v2 applies unless this document changes it.

Disclosure: this addendum was written after the confirmatory analysis of the Llama main run (400 problems) was seen. The hypotheses below are taken from those results, and their directions are fixed by them. A dry run of `analyze.py` was made on the Llama main-run data restricted to the 100 problems and 4 arms used here, to check the pipeline and preview interval widths (numbers under Reference). No output of DeepSeek-R1-Distill-Qwen-7B has been generated or seen.

## Question

Do the main-run results hold in a second model family? DeepSeek-R1-Distill-Qwen-7B is distilled from the same DeepSeek-R1 outputs as the main-run model, on a Qwen base instead of a Llama base. A difference between the two runs can therefore be attributed to the base model (family, and size: 7B against 8B), not to the distillation data.

## Claims (directions fixed by the Llama main run)

The primary estimand is unchanged from v2: the slope of tau on s for log tokens after the fork, adjusted for log position and log remaining length (claim R3). H1 is not restated; v2 governs it. All four claims below replicate main-run results. R3 is the v2 primary estimand; R1, R2 and R4 come from secondary analyses that v2 prespecified (mean effect, specificity check, accuracy by state group).

- **R1: the ban shortens traces.** Mean tau of the rest-of-trace ban on log tokens after the fork is negative (Llama: -0.229 [-0.244, -0.215]).
- **R2: the effect is specific to the markers.** Marker ban-rest minus placebo ban-rest on log tokens is negative (Llama: -0.257 [-0.274, -0.240]).
- **R3 (primary, as in v2): the length cut does not depend on state.** Same estimand and smallest-effect-of-interest rule as v2: the slope of tau on s adjusted for log position and log remaining length, and both relative-cut checks against 5 points.
- **R4: the ban costs more accuracy when the current answer is wrong.** The change in accuracy from the rest-of-trace ban is lower for forks below 0.5 than above 0.5 (Llama, a secondary analysis in v2: -3.09 points [-4.04, -2.18]). Fixed here before any Qwen output, so it is a confirmatory test of a result first found in a secondary analysis.

## Decision rules (fixed before generation)

95% cluster-bootstrap intervals over problems, 2,000 resamples, as in v2. Each claim is judged on its own interval:

| Claim | Replicates | Does not replicate | Inconclusive |
| --- | --- | --- | --- |
| R1 | interval of mean tau entirely below 0 | interval entirely at or above 0 | otherwise |
| R2 | interval of the marker-minus-placebo difference entirely below 0 | interval entirely at or above 0 | otherwise |
| R3 | v2 rule: both relative-cut intervals inside +/-5 points | an interval excludes 0 and reaches 5 points or more | otherwise (v2: "inconclusive") |
| R4 | interval of the below-minus-above accuracy change entirely below 0 | interval entirely at or above 0 | otherwise |

No correction for multiple claims: each is a directional replication of one prespecified effect, and all four are reported whatever their outcome. The dry run (Reference) suggests R3 may well come out inconclusive at 100 problems; that outcome is reported as such and is not a failure to replicate.

**Threshold rule.** As in v2, the threshold stays 0.5. If the below or the above group holds fewer than 15% of the Qwen forks, R4 is tested instead by the slope of the accuracy change on s, adjusted for log position and log remaining length (positive slope = replicates; same interval rules). This is checked by the threshold report at the end of phase 1, before any branching.

## Design changes from v2

- **Model:** deepseek-ai/DeepSeek-R1-Distill-Qwen-7B, BF16, vLLM 0.34.0, A100 80GB. Sampling, prompt, token cap (16,000), probes (8 per fork, same suffix), forks per trace (3), marker and placebo definitions, ban rule (v3) and grading are unchanged.
- **Problems:** 100 of the 400 confirmatory problems, 20 per MATH level, 2 seeds (200 baseline traces). Selected deterministically by `baseline --limit 200 --stratify --exclude runs/pilot/pilot_baselines.jsonl`; the list is `tools/pod/qwen/subset_problems.txt` (sha256 `645479b625fe19d163347d8b9d13c473acd0e89cfaef1b35db1cbd6ec481bb42`). The same problems were run with Llama in the main run, so the two models can be compared problem by problem.
- **Arms:** free, ban rest, placebo free, placebo ban rest, K = 8 (`--window-frac 0`). The one-token and one-sentence bans are dropped: they had no length effect in the pilot or in the main run.
- **Probes along branches:** optional (`phase3_optional.sh`). They feed only "tokens after the first correct answer", which is not among the claims above. Whether they run is decided from phase-1 speed, before phase 2 starts, and recorded.
- **Outputs:** `runs/qwen7b/`.

## Checked before the tag (no GPU)

- The Qwen distill's chat prompt is identical to the Llama distill's, including the opening `<think>\n`.
- The ban scan finds 14 single marker tokens, as for Llama, and every Wait/Hmm spelling tested is blocked, including split spellings ("H"+"mmm", "h"+"mm"). `</think>` is one token (151649). The probe suffix tokenizes the same way.
- `analyze.py` runs on a 4-arm, 100-problem design without branch probes.

## Stopping and time rules

- Phase 1 stops if the smoke test or the greedy ban check fails, or if it does not produce exactly 200 baselines.
- If the phase-1 timing log projects phase 2 at more than 20 GPU-hours, the forks from seed 1 are removed from `forks.jsonl` before the placebo step (100 baseline traces remain in use), and this is recorded as a deviation before phase 2. No other cut is allowed.
- Nothing is re-run after outcomes are seen, except to recover a crashed step from its saved file (every step resumes).

## Analysis

```bash
python -m waitpilot.analyze --forks runs/qwen7b/forks.jsonl,runs/qwen7b/placebo.jsonl --branches runs/qwen7b/branches.jsonl --out-dir runs/qwen7b/analysis --label qwen-replication
```

Add `--branch-probes runs/qwen7b/branch_probes.jsonl` if phase 3 ran. The claims above are read from report sections 1 and 2 (R3), 1 (R1, "mean effect of the ban"), 5 (R2) and 6 (R4: "below minus above"; under the threshold rule, "slope on s (+cov)"). Everything else in the report, and any direct Llama-vs-Qwen comparison on the shared problems, is exploratory.

## Reference: dry run on Llama data (same 100 problems, 4 arms)

Not a prediction for Qwen; shown so the expected interval widths are on record.

- 559 marker forks; below 42%, at 1%, above 57%.
- R4: below-minus-above accuracy change -3.69 points [-6.40, -1.40].
- R1: mean tau -0.229 [-0.259, -0.201].
- R2: difference -0.257 [-0.292, -0.222].
- R3: below-minus-above relative cut +0.6 points [-3.1, +4.4] (inside 5 points); fitted change s = 0 to 1 -2.0 points [-6.7, +2.9] (inconclusive).

## Deviations

Any change after the tag is added here with its date and reason, and the text above is not edited.

### 2026-12-09, after generation finished and before the analysis was run

Written from the run's logs, file counts and timing log only. No outcome had been computed.

1. **Image.** The pod ran `runpod/pytorch:3.0.0-cu1320-torch280-ubuntu2404`, not the main run's `2.2.0` image (the README said "same image"). vLLM is the same (0.34.0), installed from the same `requirements-cloud.txt`. FlashInfer's kernel compilation needed `CUDA_HOME` pointed at the pip-installed CUDA 13 toolkit (`/workspace/cuda_env.sh`). The smoke test failed twice at engine start for this reason (`smoke_failed_cuda.log`, `smoke_failed_cuda2.log`), before any baseline was generated; the third attempt passed, with 0 ban leaks.
2. **Storage.** The pod had no persistent volume, so all outputs were on container disk until copied off. No data was lost. Every file was copied to the local machine and checked by sha256 before the pod was stopped.
3. **Phase 3 was run.** The decision was made before phase 2 started: at 18:05 UTC on 9 December, phase 2 and phase 3 were launched as one chained command (phase 3 to run only if phase 2 exited 0). It was not written down at the time; this entry records it. Phase 2 took about 4 GPU-hours, under the 20-hour limit, so no seed was cut.
4. **Code version.** Every record carries code version `598ff80` (the commit tagged `prereg-v3`) and ban version v3. Checked on 10 December, before the analysis, by `tools/analysis/check_data_qwen.py` (all 35,642 records; all other checks passed too, including 0 ban leaks).
5. **Status line.** The header still says "DRAFT"; the document was tagged `prereg-v3` at 14:24 UTC on 9 December, before the first Qwen baseline (15:39 UTC). The header is left as it was.
