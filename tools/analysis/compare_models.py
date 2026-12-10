"""EXPLORATORY (prereg-v3: any direct Llama-vs-Qwen comparison is exploratory).
Descriptive comparison of the Qwen replication with the Llama main run on the same 100 problems.

Usage, from the repo root, after both analyses have run:
  python tools/analysis/compare_models.py
Reads runs/qwen7b/ and runs/llama_subset100/ (the Llama main run cut to the same 100 problems and 4 arms),
plus runs/main/baselines.jsonl. Writes runs/qwen7b/analysis/compare_llama.txt."""
import csv, json, math
from collections import defaultdict
import numpy as np
from scipy import stats

Q, L = "runs/qwen7b/", "runs/llama_subset100/"
OUT = Q + "analysis/compare_llama.txt"
lines = []
def p(s=""):
    print(s); lines.append(s)

def load(path, drop=("output", "prompt_token_ids", "output_token_ids", "continuation_token_ids")):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            for k in drop:
                r.pop(k, None)
            out.append(r)
    return out

qb = load(Q + "baselines.jsonl")
ids = {r["unique_id"] for r in qb}
lb = [r for r in load("runs/main/baselines.jsonl") if r["unique_id"] in ids]
models = {"Llama-8B": lb, "Qwen-7B": qb}

p("EXPLORATORY comparison: DeepSeek-R1-Distill-Llama-8B (main run) vs DeepSeek-R1-Distill-Qwen-7B (replication)")
p(f"Same {len(ids)} problems, seeds 0 and 1. Descriptive only: no intervals unless stated.")
p("")
p("1. BASELINE TRACES (no ban)")
p(f"   {'':10s} {'traces':>6s} {'accuracy':>9s} {'truncated':>9s} {'mean tok':>9s} {'median':>7s} {'Wait/1k':>8s} {'Hmm/1k':>7s} {'subst/1k':>8s}")
for m, bs in models.items():
    tok = np.array([b["n_tokens"] for b in bs])
    w = sum(b["marker_counts"].get("wait", 0) for b in bs); h = sum(b["marker_counts"].get("hmm", 0) for b in bs)
    sub = sum(sum(b["substitute_counts"].values()) for b in bs)
    p(f"   {m:10s} {len(bs):6d} {np.mean([b['correct'] and not b['truncated'] for b in bs]):9.1%} "
      f"{np.mean([b['truncated'] for b in bs]):9.1%} {tok.mean():9.0f} {np.median(tok):7.0f} "
      f"{1000*w/tok.sum():8.2f} {1000*h/tok.sum():7.2f} {1000*sub/tok.sum():8.2f}")
p("   by level (accuracy / mean tokens):")
for lv in range(1, 6):
    row = []
    for m, bs in models.items():
        s = [b for b in bs if b["level"] == lv]
        row.append(f"{m} {np.mean([b['correct'] and not b['truncated'] for b in s]):5.1%} / {np.mean([b['n_tokens'] for b in s]):6.0f}")
    p(f"   level {lv}: " + "    ".join(row))

def per_problem(bs, f):
    d = defaultdict(list)
    for b in bs:
        d[b["unique_id"]].append(f(b))
    return {k: np.mean(v) for k, v in d.items()}
pa = {m: per_problem(bs, lambda b: float(b["correct"] and not b["truncated"])) for m, bs in models.items()}
pt = {m: per_problem(bs, lambda b: math.log(b["n_tokens"])) for m, bs in models.items()}
common = sorted(ids)
r_acc = stats.spearmanr([pa["Llama-8B"][k] for k in common], [pa["Qwen-7B"][k] for k in common])
r_tok = stats.pearsonr([pt["Llama-8B"][k] for k in common], [pt["Qwen-7B"][k] for k in common])
p(f"   per-problem agreement: accuracy Spearman {r_acc.statistic:+.2f}; log tokens Pearson {r_tok.statistic:+.2f} (n={len(common)} problems)")
p("")

p("2. FORKS (marker forks; s from 8 probes)")
for m, path in (("Llama-8B", L), ("Qwen-7B", Q)):
    fk = load(path + "forks.jsonl")
    s = np.array([f["s"] for f in fk])
    kinds = defaultdict(int)
    for f in fk:
        kinds[f["marker_kind"]] += 1
    p(f"   {m:10s} n={len(fk):4d} ({len(fk)/200:.2f} per trace)  first-marker {np.mean([f['is_first_marker'] for f in fk]):4.0%}  "
      f"s=0 {np.mean(s==0):4.0%}  0<s<1 {np.mean((s>0)&(s<1)):4.0%}  s=1 {np.mean(s==1):4.0%}  "
      f"below {np.mean(s<0.5):4.0%} above {np.mean(s>0.5):4.0%}  kinds {dict(kinds)}  mean p_marker {np.mean([f['p_marker'] for f in fk]):.2f}")
p("")

def per_fork(path):
    with open(path + "analysis/per_fork.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["is_placebo"] == "False" and r["tau_log_len_ban_rest"]]
pf = {"Llama-8B": per_fork(L), "Qwen-7B": per_fork(Q)}
p("3. REST-OF-TRACE BAN, by MATH level (marker forks; mean tau on log tokens, and mean accuracy change in points)")
for lv in "12345":
    row = []
    for m, rows in pf.items():
        s = [r for r in rows if r["level"] == lv]
        row.append(f"{m} n={len(s):3d} tau {np.mean([float(r['tau_log_len_ban_rest']) for r in s]):+.3f} "
                   f"acc {100*np.mean([float(r['tau_correct_ban_rest']) for r in s]):+5.1f}")
    p(f"   level {lv}: " + "   ".join(row))
p("")
p("4. PROBLEM BY PROBLEM: does the ban's length effect line up across models? (mean tau per problem)")
pt2 = {m: per_problem([{"unique_id": r["unique_id"], "v": float(r["tau_log_len_ban_rest"])} for r in rows], lambda b: b["v"])
       for m, rows in pf.items()}
both = sorted(set(pt2["Llama-8B"]) & set(pt2["Qwen-7B"]))
x = [pt2["Llama-8B"][k] for k in both]; y = [pt2["Qwen-7B"][k] for k in both]
p(f"   problems with marker forks in both models: {len(both)}")
p(f"   Pearson {stats.pearsonr(x, y).statistic:+.2f}, Spearman {stats.spearmanr(x, y).statistic:+.2f}")
p(f"   problems where the ban shortens on average: Llama {np.mean(np.array(x)<0):.0%}, Qwen {np.mean(np.array(y)<0):.0%}")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
