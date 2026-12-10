# Scripts run alongside the confirmatory analysis

Run from the repo root. The confirmatory analysis itself is `python -m waitpilot.analyze` (command in `runs/main/analysis/REVIEW.md`).

- `check_data.py`: integrity checks on `runs/main` before the analysis. No outcomes are computed.
- `rerun_mixed.py`: rerun of report section 14 (mixed models) only, after the logistic model ran out of memory. Same code and inputs, with the branch text fields dropped.
- `exploratory_accuracy.py`: EXPLORATORY, not preregistered. Follow-up on report section 6 (accuracy by state): truncation breakdown, placebo control, ban windows, difficulty levels, spread across problems.

Qwen replication (prereg v3, `runs/qwen7b`):

- `check_data_qwen.py`: integrity checks on `runs/qwen7b` before the analysis (counts, K = 8, 0 leaks, code and ban versions, problem list). No outcomes are computed.
- `make_llama_subset.py`: builds `runs/llama_subset100`, the Llama main run on the same 100 problems and 4 arms (used for the prereg-v3 dry run and the comparison).
- `exploratory_accuracy.py runs/qwen7b`: the same exploratory follow-up as for Llama; takes the run folder as an argument (default `runs/main`).
- `compare_models.py`: EXPLORATORY, descriptive side-by-side of the two models on the shared problems (baselines, forks, levels, per-problem agreement). Writes `runs/qwen7b/analysis/compare_llama.txt`.
- `model_difference.py`: EXPLORATORY, paired cluster bootstrap of Qwen minus Llama for the R1, R2 and R4 statistics. Writes to stdout (saved as `runs/qwen7b/analysis/model_difference.txt`).

Confirmatory Qwen command (prereg v3): `python -m waitpilot.analyze --forks runs/qwen7b/forks.jsonl,runs/qwen7b/placebo.jsonl --branches runs/qwen7b/branches.jsonl --branch-probes runs/qwen7b/branch_probes.jsonl --out-dir runs/qwen7b/analysis --label qwen-replication`
