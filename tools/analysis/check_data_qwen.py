"""Integrity checks on runs/qwen7b (prereg v3) before the confirmatory analysis. No outcomes are computed."""
import json, sys
from collections import Counter, defaultdict

d = sys.argv[1] if len(sys.argv) > 1 else "runs/qwen7b"
subset = sys.argv[2] if len(sys.argv) > 2 else "tools/pod/qwen/subset_problems.txt"

def load(name):
    with open(f"{d}/{name}", encoding="utf-8") as f:
        return [json.loads(l) for l in f]

problems = []
def check(ok, msg):
    print(("OK   " if ok else "FAIL ") + msg)
    if not ok:
        problems.append(msg)

bases, forks, plac = load("baselines.jsonl"), load("forks.jsonl"), load("placebo.jsonl")
want = {l.split()[-1] for l in open(subset, encoding="utf-8") if l.strip() and not l.startswith("#")}
ids = {r["unique_id"] for r in bases}
check(len(bases) == 200, f"baselines: {len(bases)} (expect 200 = 100 problems x 2 seeds)")
check(ids == want, f"baseline problems equal subset_problems.txt: {len(ids)} vs {len(want)}, diff {len(ids ^ want)}")
check(len(forks) == len(plac), f"forks {len(forks)} = placebo forks {len(plac)}")
check(all(f.get("is_placebo") for f in plac) and not any(f.get("is_placebo") for f in forks), "placebo flags consistent")
fids = [f["fork_id"] for f in forks] + [f["fork_id"] for f in plac]
check(len(set(fids)) == len(fids), f"fork ids unique: {len(set(fids))}/{len(fids)}")
models = Counter(r.get("model") for r in bases)
print(f"     models in baselines: {dict(models)}")

per_fork = defaultdict(Counter); bids = set(); dups = leaks = banned = trunc = n = 0
cv, bv = Counter(), Counter()
with open(f"{d}/branches.jsonl", encoding="utf-8") as f:
    for line in f:
        b = json.loads(line); n += 1
        dups += b["branch_id"] in bids; bids.add(b["branch_id"])
        per_fork[b["fork_id"]][(b["arm"], b["window"])] += 1
        if b["arm"] == "ban":
            banned += 1; leaks += int(b.get("leaked_markers") or 0)
        cv[b["code_version"]] += 1; bv[b["ban_version"]] += 1; trunc += bool(b["truncated"])
check(n == 16 * len(fids), f"branches: {n} (expect {16*len(fids)} = 16 per fork)")
check(dups == 0, f"duplicate branch ids: {dups}")
check(leaks == 0, f"ban leaks in {banned} banned continuations (marker + placebo forks): {leaks}")
check(set(per_fork) == set(fids), f"forks with branches: {len(per_fork)} (expect {len(fids)})")
pat = Counter(tuple(sorted(c.items())) for c in per_fork.values())
for p, k in pat.most_common():
    print(f"     {k:>5} forks with arms {p}")
check(all(v == 8 for c in per_fork.values() for v in c.values()), "every arm has K = 8 per fork")
print(f"     truncated continuations: {trunc} ({trunc/n:.2%})  [count only]")
for recs in (bases, forks, plac):
    cv.update(r.get("code_version") for r in recs)
pn = pdups = 0; pids = set()
with open(f"{d}/branch_probes.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line); pn += 1
        pdups += r["branch_id"] in pids; pids.add(r["branch_id"])
        cv[r.get("code_version")] += 1
check(len(cv) == 1 and next(iter(cv)).startswith("598ff80"), f"code versions (all files): {dict(cv)}")
check(set(bv) == {"v3"}, f"ban versions: {dict(bv)}")
check(pn == n and pdups == 0, f"branch probes: {pn}, duplicates {pdups}")
check(pids == bids, f"branch probes cover every branch: missing {len(bids - pids)}, extra {len(pids - bids)}")
print("\nALL CHECKS PASSED" if not problems else f"\n{len(problems)} CHECK(S) FAILED")
