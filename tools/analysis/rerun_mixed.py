"""Rerun only section 14 (mixed models) of analyze.py, unchanged, with the large text fields
dropped from branch records so it fits in memory. Same inputs and same --exclude as the
confirmatory run. Writes runs/main/analysis/mixed_models_rerun.txt."""
import json, sys
sys.path.insert(0, ".")
from waitpilot import analyze as A

DROP = ("output", "continuation_token_ids")

def load_lean(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            for k in DROP:
                r.pop(k, None)
            out.append(r)
    return out

forks = A.load_many("runs/main/forks.jsonl,runs/main/placebo.jsonl")
skip = {r["unique_id"] for r in A.load_many("runs/pilot/pilot_baselines.jsonl")}
forks = [f for f in forks if f["unique_id"] not in skip]
for f in forks:
    A._PROBES[f["fork_id"]] = f.get("probe_correct")
branches = load_lean("runs/main/branches.jsonl")
probes = A.load_many("runs/main/branch_probes.jsonl")
rows = A.per_fork_table(forks, branches, probes)
res = A.mixed_models(branches, rows)
text = ("Rerun of section 14 only (mixed models), 2026-12-07, because the logistic model in the\n"
        "confirmatory run failed with a memory error. Same code (analyze.mixed_models), same\n"
        "inputs and exclusions; the branch text fields were dropped before loading to save memory.\n\n"
        + "\n".join("   " + l for l in res["lines"]) + "\n")
print(text)
with open("runs/main/analysis/mixed_models_rerun.txt", "w", encoding="utf-8") as f:
    f.write(text)
