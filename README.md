| Location     | Description                                   | Link                                                                    |
|--------------|-----------------------------------------------|-------------------------------------------------------------------------|
| GitHub       | Code, preregistrations, decisions log          | https://github.com/zekcyt/wait-pilot                                    |
| Google Drive | Run data and results (`runs/`), SHA-256 checksums | https://drive.google.com/drive/folders/1daVu0iCOdzMr6zL2U1MVWc_WfYgM4b0L |

# wait-pilot

What happens to a reasoning model's chain of thought when its "Wait"-style re-checking
markers are banned during generation? Is a given "Wait" **causal** (it triggers a re-check
that changes the trace), **stylistic** (the model re-checks anyway with other words), or
neither?

Models: DeepSeek-R1-Distill-Llama-8B (main run) and DeepSeek-R1-Distill-Qwen-7B
(replication). Problems: MATH-500. The analysis plans are preregistered and tagged:

| Plan | File | Tag |
|---|---|---|
| Pilot plan (v1) | `docs/preregistration.md` | `prereg-v1` |
| Llama-8B main run (v2), with recorded deviations | `docs/preregistration_v2.md` | `prereg-v2` |
| Qwen-7B replication addendum (v3), with recorded deviations | `docs/preregistration_v3_qwen.md` | `prereg-v3` |

Decisions and their reasons: `docs/decisions.md`.

## Status

Complete. All runs are done and analyzed:

- **Pilot** (exploratory): 100 problems, 287 forks, 12,056 continuations.
- **Main run** (confirmatory, `prereg-v2`): Llama-8B, the 400 problems not used in the pilot,
  2,261 marker forks and 2,261 placebo forks, 81,664 continuations, 0 ban leaks.
- **Replication** (confirmatory, `prereg-v3`): Qwen-7B, 100 of the 400 problems (20 per
  level), 537 marker forks and 537 placebo forks, 17,184 continuations, 0 ban leaks.

Main findings: a rest-of-trace ban on "Wait"/"Hmm" cuts the remaining reasoning by about a
fifth (Llama 20.5%, Qwen 17.6%), specifically to the markers (a matched placebo-word ban
lengthens it slightly), and by the same share whether the model's current answer is right
or wrong. In Llama-8B the ban costs accuracy only when the current answer is wrong
(−3.1 points for wrong states relative to right ones); in Qwen-7B that contrast is small and inconclusive.

## Reproducing the paper's numbers (no GPU needed)

1. Clone this repository and install the local requirements (see Setup below).
2. Download `runs/` from the Google Drive folder above into the repository root, and check
   the files against the SHA-256 checksums stored there. The largest Qwen file is split into
   parts; the folder has instructions for joining them.
3. Run the confirmatory analyses (commands under Analysis below). Each writes `report.txt`,
   `summary.json`, `per_fork.csv` and figures to its output folder.
4. The integrity checks and exploratory analyses are in `tools/analysis/` (see its README).

Every record carries the git commit that produced it (`code_version`): `a740289` for the
main run and `598ff80` for the replication. Generation itself needs an A100 80GB and vLLM;
see "Running on the pod" and `tools/pod/qwen/README.md`.

## Limitations

- Two models, both distilled from the same DeepSeek-R1 outputs, and one benchmark
  (MATH-500). Results may not carry over to RL-trained models or other tasks.
- The replication is smaller (100 problems) and has no one-token or one-sentence ban arms.
- The state dependence of accuracy was a secondary outcome in the main run; the logistic
  mixed model did not converge in either run, so accuracy rests on the cluster bootstrap.
- Re-checks are detected by keywords and substitute phrases, so re-checks phrased in other
  words are missed.
- Sampling uses vLLM; batch size can change floating-point rounding, so continuations are
  reproducible per request only up to that rounding.

Deviations from the preregistered plans are listed at the end of each preregistration file.

## Layout

```
README.md, requirements.txt (local), requirements-cloud.txt (GPU pod)
docs/        preregistrations v1–v3, decisions log, commit map
waitpilot/   the experiment code (one Python package)
tools/       helpers: analysis/ (integrity checks, exploratory analyses, figures), pod/ (run scripts)
runs/        all data and results (not in git; on Google Drive)
  calibration/      local Hugging Face runs (pilot.py)
  smoke/            pipeline test on the pod
  pilot/            threshold pilot batch and the exploratory branch run
  main/             Llama-8B main run
  qwen7b/           Qwen-7B replication
  llama_subset100/  the Llama main run restricted to the 100 replication problems
  reviews/          text dumps for reading traces by hand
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
python -m waitpilot.analyze --forks runs/qwen7b/forks.jsonl,runs/qwen7b/placebo.jsonl --branches runs/qwen7b/branches.jsonl --branch-probes runs/qwen7b/branch_probes.jsonl --out-dir runs/qwen7b/analysis --label qwen-replication
python -m waitpilot.analyze --forks runs/pilot/pilot_forks.jsonl,runs/pilot/pilot_placebo.jsonl --branches runs/pilot/pilot_branches.jsonl --branch-probes runs/pilot/pilot_branch_probes.jsonl --out-dir runs/pilot/analysis_v2 --label exploratory
```

The first command is the main run (confirmatory), the second the Qwen replication
(confirmatory), the third the pilot re-analysed with the same code (exploratory).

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
