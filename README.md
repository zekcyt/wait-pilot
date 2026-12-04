| Location     | Description                     | Link                                                                                             |
|--------------|---------------------------------|--------------------------------------------------------------------------------------------------|
| GitHub       | Code, Data, Preregs, decisions | https://github.com/zekcyt/wait-pilot                                      |
| Google Docs  | Paper draft                     | https://docs.google.com/document/d/11Jt1lnb-IgHGP_uFhjyfHVoC4j_dLsopbF9doPSqDCg/edit?usp=sharing |
| Google Drive | Organization of Docs            | https://drive.google.com/drive/folders/1daVu0iCOdzMr6zL2U1MVWc_WfYgM4b0L?usp=sharing             |

# wait-pilot

What happens to a reasoning model's chain of thought when its "Wait"-style re-checking
markers are banned during generation? Is a given "Wait" **causal** (it triggers a re-check
that changes the trace), **stylistic** (the model re-checks anyway with other words), or
neither?

Model: DeepSeek-R1-Distill-Llama-8B. Problems: MATH-500. The analysis plan is in
`docs/preregistration.md` (v1, tag `prereg-v1`) and `docs/preregistration_v2.md` (tag
`prereg-v2`, the plan for the main run). Decisions and their reasons: `docs/decisions.md`.

Status: stage 1 (pilot) done on an A100. Threshold pilot batch: 100 problems, 287 forks.
Exploratory free-vs-banned run on those forks with matched placebo words: 12,056
continuations, no ban leaks, analyzed. Next: finish preregistration v2 (adds a placebo for
the rest-of-trace ban and harder problems), then the main run. Data are not in git; see
the Google Drive folder above.

## Layout

```
README.md, requirements.txt (local), requirements-cloud.txt (GPU pod)
docs/        design doc, preregistration v1, v2 draft
waitpilot/   the experiment code (one Python package)
tools/       standalone helpers (environment check, 4-bit model copy, response viewer)
runs/        all data and results (not in git)
  calibration/  local Hugging Face runs (pilot.py)
  smoke/        pipeline test on the pod
  pilot/        threshold pilot batch and the exploratory branch run
  main/         main run (default output location)
  reviews/      text dumps for reading traces by hand
```

| Module (`waitpilot/`) | Purpose | Runs on |
|---|---|---|
| `common.py` | settings, marker ban (Wait and Hmm incl. split spellings like "H"+"mmm"; "Actually" counted, not banned), fork detection | both |
| `grading.py` | answer grading: every box in the final section, sets vs ordered tuples, math-verify | both |
| `cloud_generate.py` | vLLM generation: baselines, branches (free / ban rest on every fork and placebo; one-token and sentence bans on a 25% subset), smoke test | pod |
| `probes.py` | forced-answer probes: fork state s (8 probes), placebo forks, threshold check, branch probes | pod |
| `analyze.py` | the prereg-v2 analysis: log-length slope on s, 5-point SESOI check, placebo specificity, accuracy, difficulty, dose-response, mixed models; figures | local |
| `regrade.py` | regrade any records file offline | local |
| `pilot.py` | original local experiment with Hugging Face transformers (8 GB GPU, 4-bit) | local |
| `summarize.py`, `inspect_records.py` | quick tables and readable views of `pilot.py` records | local |

Run everything **from the repository root** as a module: `python -m waitpilot.<module> ...`.

## Setup

Python 3.11 or 3.12.

**Local** (analysis, and `pilot.py` on a consumer GPU): install PyTorch with the CUDA build
for your machine (https://pytorch.org/get-started/locally/), then

```bash
python -m pip install -r requirements.txt
```

**GPU pod** (Linux): vLLM brings its own PyTorch, pinned to the version the pilot ran on.

```bash
python -m pip install -r requirements-cloud.txt
hf download deepseek-ai/DeepSeek-R1-Distill-Llama-8B      # about 16 GB, not gated
```

## Running on the pod

```bash
python -m waitpilot.cloud_generate smoke                  # must print SMOKE TEST PASSED
```

**Threshold pilot batch** (done): baselines and fork probes only.

```bash
python -m waitpilot.cloud_generate baseline --limit 100 --stratify --seeds 0 --out runs/pilot/pilot_baselines.jsonl
python -m waitpilot.probes forks --baselines runs/pilot/pilot_baselines.jsonl --out runs/pilot/pilot_forks.jsonl
python -m waitpilot.probes threshold runs/pilot/pilot_forks.jsonl
```

**Exploratory branch run on the pilot forks** (done): marker arms plus matched placebo words.

```bash
python -m waitpilot.probes placebo --baselines runs/pilot/pilot_baselines.jsonl --forks runs/pilot/pilot_forks.jsonl --out runs/pilot/pilot_placebo.jsonl
python -m waitpilot.cloud_generate branch --forks runs/pilot/pilot_forks.jsonl,runs/pilot/pilot_placebo.jsonl --baselines runs/pilot/pilot_baselines.jsonl --out runs/pilot/pilot_branches.jsonl
python -m waitpilot.probes branch --branches runs/pilot/pilot_branches.jsonl --forks runs/pilot/pilot_forks.jsonl,runs/pilot/pilot_placebo.jsonl --baselines runs/pilot/pilot_baselines.jsonl --out runs/pilot/pilot_branch_probes.jsonl --probe-every 3
```

The pilot ran on the code at `eb32b10` (4 probes per fork, "Actually" banned, other arms).
The current defaults follow preregistration v2, so re-running these commands now gives the
main-run setup, not the pilot's.

**Main run** (`prereg-v2`): the 400 problems not used in the pilot, two seeds, outputs under
`runs/main/` (the defaults).

```bash
python -m waitpilot.cloud_generate baseline --seeds 0,1 --exclude runs/pilot/pilot_baselines.jsonl
python -m waitpilot.probes forks --baselines runs/main/baselines.jsonl
python -m waitpilot.probes threshold runs/main/forks.jsonl      # first step: group shares, fixed rule
python -m waitpilot.probes placebo --baselines runs/main/baselines.jsonl --forks runs/main/forks.jsonl
python -m waitpilot.cloud_generate branch --forks runs/main/forks.jsonl,runs/main/placebo.jsonl --baselines runs/main/baselines.jsonl
python -m waitpilot.probes branch --branches runs/main/branches.jsonl --forks runs/main/forks.jsonl,runs/main/placebo.jsonl --baselines runs/main/baselines.jsonl
```

Every step resumes where it stopped. Every command starts with a greedy ban check and stops
if the ban has no effect (`--ban-impl ids`, the default, passes the exact ban rule to vLLM as
token sequences). Every vLLM call is logged to `timing_log.jsonl` next to the output file:
stage, requests, prompt tokens (computed and cache hits), generated tokens, seconds and speed
(`processed_tok_per_s`). Token IDs are saved with every
record, so fork prefixes are rebuilt exactly, and every record carries the git commit it was
made with (`code_version`).

## Analysis (local, no GPU)

```bash
python -m waitpilot.analyze --forks runs/main/forks.jsonl,runs/main/placebo.jsonl --branches runs/main/branches.jsonl --branch-probes runs/main/branch_probes.jsonl --exclude runs/pilot/pilot_baselines.jsonl --label confirmatory
python -m waitpilot.analyze --forks runs/pilot/pilot_forks.jsonl,runs/pilot/pilot_placebo.jsonl --branches runs/pilot/pilot_branches.jsonl --branch-probes runs/pilot/pilot_branch_probes.jsonl --out-dir runs/pilot/analysis_v2 --label exploratory
```

Writes `report.txt`, `summary.json`, `per_fork.csv` and figures, in the order of
preregistration v2. The primary outcome is tokens after the fork on a log scale; a negative
effect means the ban shortens the trace. Intervals are 95% cluster-bootstrap intervals over
problems. The mixed models need `statsmodels` (in `requirements.txt`).

## Local experiment (`pilot.py`, consumer GPU)

The original pilot: each problem is solved twice with the same seed, once normally and once
with every marker token banned. `--suppress-from paragraph` leaves the opening paragraph
unbanned so paired runs share it.

```bash
python -m waitpilot.pilot --scan-markers                 # which tokens are banned (no GPU)
python tools/save_4bit.py                                # once: 4-bit copy for an 8 GB card
python -m waitpilot.pilot --model F:/models/r1-distill-llama-8b-nf4 --levels 4,5 --limit 15 \
    --seeds 0,1 --suppress-from paragraph --out runs/calibration/calib_l45_para.jsonl
python -m waitpilot.summarize runs/calibration/calib_l45_para.jsonl --show-leaks
python -m waitpilot.inspect_records runs/calibration/calib_l45_para.jsonl > runs/reviews/review.txt
```

An output file only holds records made with the same model, token cap, `--suppress-from`
and ban version; `pilot.py` refuses to mix them. Local 4-bit runs are for checking the
pipeline: hard problems slow down sharply near 3,000 tokens on an 8 GB card.

## Grading

`grading.py` parses every `\boxed{}` in the final section. A gold comma list such as `-2,1`
is compared as a set, so `\boxed{1}, \boxed{-2}` is correct; bracketed answers such as
`(3, \frac{\pi}{2})` keep their order. Equivalence uses math-verify, OR a strict string and
number match. Older records can be regraded with `python -m waitpilot.regrade <file>`.
