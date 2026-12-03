# Decisions log: Wait-Pilot

One line per decision: what was decided, why, and where the evidence is. Add new entries at the bottom of each section. Dates are given where known. "By" means the latest date I can confirm. The local pipeline was committed on 2026-11-16 (b66599f) and the response viewer on 2026-11-19, so the calibration review fell between those dates and 2026-11-22.

Canonical sources: code, data and preregistrations live in the GitHub repo (zekcyt/wait-pilot). Other copies (design doc, project docs) are working copies.

## 1. Question and framing

| Date | Decision | Why |
| --- | --- | --- |
| 2026-11-15 | Study what happens to DeepSeek-R1-Distill-Llama-8B's chain of thought on MATH-500 when "Wait"-type markers are suppressed at decoding | Starting point of the pilot |
| by 2026-11-22 | Replace a binary causal-vs-stylistic label with a continuous, state-dependent score tau(s) | Papers found already address the binary question; the open part is how the effect varies with the model's current state |
| by 2026-11-22 | Use branching (resample continuations from shared prefixes) instead of generating many full independent traces | Gives far more data per unit of compute; the effective sample size is the number of problems and forks, not continuations |
| by 2026-11-23 | Working gap question: how much does a marker matter, and does it depend on whether the current answer is right or wrong | Proposed after the first literature pass |
| 2026-11-25 | Frame the effect as allowing vs banning a marker, not saying it | In the free arm the marker is only said with probability p_wait, and substitutes may take its place, so tau measures the ban |
| 2026-11-23 | Literature check: no paper found that measures per-occurrence ban effects by current-answer state with resampling. Closest: CGRS (2508.05337), First Try Matters (2510.08308), Self-Verification Dilemma (2602.03485), Oops Wait (2601.17421), Thought Branches (2510.27484) | About 12 searches, limited; the claim is "not found", not "first". Repeat the forward-citation search before submission |

## 2. Local pipeline and calibration

| Date | Decision | Why |
| --- | --- | --- |
| 2026-11-16 | Model DeepSeek-R1-Distill-Llama-8B; temperature 0.6, top-p 0.95, top_k 0; prompt suffix asking for step-by-step reasoning and a boxed answer | Standard settings for this model |
| 2026-11-16 | Local runs in NF4 4-bit using a pre-quantized copy | The 8 GB card cannot hold BF16; the page-file error made loading the full model unreliable |
| 2026-11-16 | Suppress by setting marker token logits to -inf before temperature and top-p | Exact and simple |
| 2026-11-16 | Find marker token IDs by scanning the vocabulary | "Wait" and " Wait" are different tokens |
| by 2026-11-22 | Paragraph mode: the ban starts after the first "\n\n" | Keeps the opening shared; all calibration pairs shared their prefix past the first paragraph |
| by 2026-11-22 | Treat same-seed pairing as weak | After the first divergence the trajectories are effectively independent; pairing did not reduce noise |
| by 2026-11-22 | Calibration read: suppressed runs were shorter in 22 of 30 finished pairs (median ratio 0.83); the substitution is diffuse | See `calib_l123_para.jsonl` |
| found by 2026-11-22, built 2026-11-24 | Grade all boxed answers, not only the last | Runs 61-64 had two boxes; regrading moved calibration from 62 to 66 of 80 correct |
| found by 2026-11-22, built 2026-11-24 | Block every "hmm" spelling and "Actually", including split-token spellings | The old ban let "hmm" and "Hmmm" through |

## 3. Design of the main run

| Date | Decision | Why |
| --- | --- | --- |
| 2026-11-24 | Preregistration v1 committed and tagged (`prereg-v1`); OSF only if publication looks likely | Cheap timestamp now, heavier registration only if needed |
| 2026-11-24 | State s = share of correct answers among forced-answer probes at the fork | A direct measure of whether the current answer is right |
| 2026-11-24 | Threshold 0.5, with below, at and above groups reported separately and every fork counted equally | Simple to explain; the pilot batch showed both main groups well populated |
| 2026-11-24 | Primary estimand: slope of tau on s, with fork position (prefix length) as a covariate | Early forks are mostly unsolved and late ones solved, so state and position are tangled |
| 2026-11-24 | No forced-Wait arm | Evidence that appending "Wait" helps comes from non-reasoning models (Self-Correction Bench) |
| 2026-11-24 | K = 8 continuations per arm per fork | About 0.25 standard error on a single fork's accuracy effect; the design pools across forks and problems |
| 2026-11-24 | Token cap 16,000 | Only 1% of pilot traces truncated at this cap |
| 2026-11-24 | MATH-500, levels 1-5, 2 seeds per problem | Levels 4-5 are where wrong states exist |
| 2026-11-25 | Primary outcome: total tokens after the fork, log scale; accuracy secondary | 94% pilot accuracy and only 6 wrong endings leave accuracy little room; length has been the clearer signal since the first smoke test |
| 2026-11-25 | Primary banned arm blocks markers from the fork to the end of the trace | Stated explicitly so the estimand is unambiguous; shorter windows are subset arms |
| 2026-11-25 | 8 probes per fork (s in steps of 0.125) | Reduces misclassification of s; costs little |
| 2026-11-25 | Truncated traces count as incorrect; length capped at 16,000; sensitivity analysis excludes them | Avoids dropping the hardest traces |
| 2026-11-25 | Logistic mixed model for accuracy and linear mixed model on log tokens, with random intercepts for problem and for trace within problem | Matches the nesting of the data |
| 2026-11-25 | The 100 pilot problems stay exploratory; confirmatory analysis uses the other 400 | Keeps pilot-informed choices out of the confirmatory result |
| 2026-11-25 | The branching run on the 287 pilot forks is exploratory | Planned after the pilot batch |
| 2026-12-01 | Add a placebo ban-rest arm; run one-token and one-sentence bans on a random 25% subset only; baseline remaining length as a covariate; probes along branches every 3rd paragraph break | Pilot showed the rest-of-trace ban has no placebo, the one-token ban has no effect, and position confounds state |
| 2026-12-03 | "Actually" is not banned and not a fork marker in the main run (the pilot banned it) | Judged less consequential than "Wait"; pilot had only 12 such forks |
| 2026-12-03 | Smallest effect of interest: 5 percentage points in the relative length cut | Sets what the main run is designed to detect and how a null is reported |
| 2026-12-04 | The 8-probe check of the group shares runs as the first step of the main run, with a fixed rule: threshold stays 0.5; if below or above holds under 15% of forks, group contrasts become descriptive and the slope on s stays primary | Lets prereg-v2 be tagged before any GPU time; the rule is set before the shares are seen |
| 2026-12-04 | Preregistration v2 tagged (`prereg-v2`) | All pre-tag items closed |

## 4. Infrastructure

| Date | Decision | Why |
| --- | --- | --- |
| 2026-11-24 | Rent one A100 80GB on RunPod; vLLM 0.34.0, BF16; budget decided after the first session | 80 GB leaves room for the KV cache and many parallel traces; RunPod is the easiest first try |
| 2026-11-24 | Ban method `--ban-impl ids` (exact token sequences passed to vLLM), with a greedy ban check at start-up | vLLM 0.34.0 has no custom logits-processor interface; this keeps the exact rule |
| 2026-11-24 | Every record stores the git commit that produced it | Results can be traced to the exact code |
| 2026-11-25 | Commit messages were rewritten and an old-to-new commit ID map committed (5084c67) | Commit IDs in earlier notes and records may be old IDs; cite the new ones |
| 2026-11-24 | Pilot batch: 100 baseline traces and 287 forks from commit 0e4584d (recorded as 85a8ddd) | Threshold check: 42% below, 2% at, 55% above 0.5; threshold stays |
| 2026-12-03 | Pin `vllm==0.34.0` in `requirements-cloud.txt` | The pilot ran on 0.34.0 and the ban uses a vLLM internal (`_bad_words_token_ids`) |
| 2026-12-03 | Timing log records prompt tokens computed and cached, and `processed_tok_per_s` | Generated tokens per second alone made prompt-heavy probe stages look up to 1,000 times slower than they ran |
| 2026-12-03 | Merge `placebo-analysis` into `main` (8f0198f) | The repo link in the stage 1 report must show the pilot pipeline |

## 5. Project and submission plan

| Date | Decision | Why |
| --- | --- | --- |
| 2026-11-24 | Submit the pilot paper by 30 November; do not rush the full run | The handbook rewards a clear question, a fair method, honest limits and reproducibility; one Platon upload only |
| 2026-11-24 | Add one step before submission: run branching (free vs banned, K = 8) on the 287 pilot forks | Without it the pilot has no ban-vs-free effect estimate |
| 2026-11-26 | The repo is canonical for code, preregistrations and decisions; keep the paper draft in one Google Doc, papers in Zotero, attachments in one Drive folder | One home per item; link, don't copy |

## 6. Open

- Estimate GPU hours for the main run from `timing_log.jsonl` (the pilot log predates the cache counts).
- First step of the main run: report the group shares on 8-probe states (rule in prereg-v2, Threshold).
