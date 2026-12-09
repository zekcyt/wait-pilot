# Qwen replication (second model family, subset)

DeepSeek-R1-Distill-Qwen-7B on 100 of the 400 confirmatory MATH-500 problems (20 per level),
2 seeds, four arms (free, ban rest, placebo free, placebo ban rest), K = 8. Outputs go to
`runs/qwen7b/`. No code changes: the model, output paths and arms are command-line options.

Checked locally before the run (no GPU):

- The Qwen distill's chat prompt is identical to the Llama distill's, including `<think>\n`.
- The ban scan finds the same 14 marker tokens; every spelling of Wait/Hmm tested, including
  split ones ("H"+"mmm", "h"+"mm"), is blocked. `</think>` is one token (151649).
- `--limit 200 --stratify --exclude runs/pilot/pilot_baselines.jsonl` selects 100 problems,
  20 per level, all in the main run's 400.

Order on the pod (A100 80GB, same image as the main run):

1. Clone the repo at this branch's commit to `/workspace/wait-pilot` and upload
   `runs/pilot/pilot_baselines.jsonl` (not in git).
2. `bash tools/pod/qwen/setup.sh`, then `bash tools/pod/local_setup.sh` (after every restart).
3. `bash tools/pod/qwen/phase1.sh`; check the smoke test, the ban check and the threshold report.
   Check speed in `runs/qwen7b/timing_log.jsonl` before phase 2.
4. `bash tools/pod/qwen/phase2.sh`.
5. Optional: `bash tools/pod/qwen/phase3_optional.sh`.

Tag the preregistration addendum (`docs/preregistration_v3_qwen.md`, tag `prereg-v3`) before step 3. The selected problems are listed in `subset_problems.txt`; phase 1 should produce baselines for exactly these.

Analysis, locally:

```bash
python -m waitpilot.analyze --forks runs/qwen7b/forks.jsonl,runs/qwen7b/placebo.jsonl --branches runs/qwen7b/branches.jsonl --out-dir runs/qwen7b/analysis --label qwen-replication
```
