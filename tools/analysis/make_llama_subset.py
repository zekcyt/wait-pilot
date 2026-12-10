"""Build runs/llama_subset100: the Llama main run restricted to the 100 Qwen problems (tools/pod/qwen/subset_problems.txt)
and to the arms used in the Qwen run (free and ban_rest). Used for the prereg-v3 dry run and the exploratory comparison.
Branch text fields are dropped to keep the file small. Then run:
  python -m waitpilot.analyze --forks runs/llama_subset100/forks.jsonl,runs/llama_subset100/placebo.jsonl \
    --branches runs/llama_subset100/branches.jsonl --branch-probes runs/llama_subset100/branch_probes.jsonl \
    --label llama-subset100 --out-dir runs/llama_subset100/analysis
"""
import json, os

ids = {l.split("\t")[1].strip() for l in open("tools/pod/qwen/subset_problems.txt", encoding="utf-8")
       if l.strip() and not l.startswith("#")}
print("problems", len(ids))
src, dst = "runs/main/", "runs/llama_subset100/"
os.makedirs(dst, exist_ok=True)
keep = set()
for name in ("forks.jsonl", "placebo.jsonl"):
    n = 0
    with open(src + name, encoding="utf-8") as f, open(dst + name, "w", encoding="utf-8") as g:
        for line in f:
            r = json.loads(line)
            if r["unique_id"] in ids:
                g.write(line); keep.add(r["fork_id"]); n += 1
    print(name, n)
n = 0
with open(src + "branches.jsonl", encoding="utf-8") as f, open(dst + "branches.jsonl", "w", encoding="utf-8") as g:
    for line in f:
        r = json.loads(line)
        if r["fork_id"] in keep and r["window"] in ("none", "rest"):
            r.pop("output", None); r.pop("continuation_token_ids", None)
            g.write(json.dumps(r) + "\n"); n += 1
print("branches", n)
n = 0
with open(src + "branch_probes.jsonl", encoding="utf-8") as f, open(dst + "branch_probes.jsonl", "w", encoding="utf-8") as g:
    for line in f:
        r = json.loads(line)
        if r["branch_id"].rsplit("|", 2)[0] in keep and ("-none|" in r["branch_id"] or "-rest|" in r["branch_id"]):
            g.write(line); n += 1
print("branch_probes", n)
