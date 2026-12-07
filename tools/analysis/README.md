# Scripts run alongside the confirmatory analysis

Run from the repo root. The confirmatory analysis itself is `python -m waitpilot.analyze` (command in `runs/main/analysis/REVIEW.md`).

- `check_data.py`: integrity checks on `runs/main` before the analysis. No outcomes are computed.
- `rerun_mixed.py`: rerun of report section 14 (mixed models) only, after the logistic model ran out of memory. Same code and inputs, with the branch text fields dropped.
- `exploratory_accuracy.py`: EXPLORATORY, not preregistered. Follow-up on report section 6 (accuracy by state): truncation breakdown, placebo control, ban windows, difficulty levels, spread across problems.
