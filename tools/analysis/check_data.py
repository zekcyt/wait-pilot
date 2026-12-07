"""Integrity checks on runs/main before the confirmatory analysis. No outcomes are computed."""
import json, sys
from collections import Counter, defaultdict

d = sys.argv[1]

def load(name):
    with open(f"{d}/{name}", encoding="utf-8") as f:
        return [json.loads(l) for l in f]

problems = []
def check(ok, msg):
    print(("OK   " if ok else "FAIL ") + msg)
    if not ok:
        problems.append(msg)

bases = load("baselines.jsonl")
forks = load("forks.jsonl")
plac = load("placebo.jsonl")
pilot = load("../pilot/pilot_baselines.jsonl")

check(len(bases) == 800, f"baselines: {len(bases)} (expect 800)")
check(len(forks) == 2261, f"forks: {len(forks)} (expect 2261)")
check(len(plac) == 2261, f"placebo forks: {len(plac)} (expect 2261)")
pilot_ids = {r["unique_id"] for r in pilot}
main_ids = {r["unique_id"] for r in bases}
check(len(main_ids) == 400, f"main problems: {len(main_ids)} (expect 400)")
check(not (pilot_ids & main_ids), f"pilot/main problem overlap: {len(pilot_ids & main_ids)}")

fork_ids = [f.get("fork_id") for f in forks] + [f.get("fork_id") for f in plac]
check(len(set(fork_ids)) == len(fork_ids), f"fork ids unique: {len(set(fork_ids))}/{len(fork_ids)}")

# Stream branches (large file); keep only the fields needed.
per_fork = defaultdict(Counter)
ids = set()
dups = 0
leaks = 0
banned_n = 0
cv = Counter(); bv = Counter(); trunc = 0; n = 0
with open(f"{d}/branches.jsonl", encoding="utf-8") as f:
    for line in f:
        b = json.loads(line)
        n += 1
        if b["branch_id"] in ids:
            dups += 1
        ids.add(b["branch_id"])
        per_fork[b["fork_id"]][(b["arm"], b["window"])] += 1
        if b["arm"] == "ban" and not b.get("is_placebo"):
            banned_n += 1
            leaks += int(b.get("leaked_markers") or 0)
        cv[b["code_version"]] += 1
        bv[b["ban_version"]] += 1
        trunc += bool(b["truncated"])

check(n == 81664, f"branches: {n} (expect 81664)")
check(dups == 0, f"duplicate branch ids: {dups}")
check(leaks == 0, f"ban leaks in {banned_n} banned continuations: {leaks}")
check(len(per_fork) == len(fork_ids), f"forks with branches: {len(per_fork)} (expect {len(fork_ids)})")
pattern = Counter(tuple(sorted(c.items())) for c in per_fork.values())
for p, k in pattern.most_common():
    print(f"     {k:>5} forks with arms {p}")
check(all(v == 8 for c in per_fork.values() for v in c.values()), "every arm has K = 8 per fork")
full = sum(1 for c in per_fork.values() if len(c) > 2)
print(f"     forks with the extra ban windows: {full} of {len(per_fork)} ({full/len(per_fork):.1%})")
print(f"     truncated continuations: {trunc} ({trunc/n:.2%})  [count only]")

for name, recs in (("baselines", bases), ("forks", forks), ("placebo", plac)):
    cv.update(r.get("code_version") for r in recs)
check(len(cv) == 1, f"code versions: {dict(cv)}")
check(set(bv) == {"v3"}, f"ban versions: {dict(bv)}")

probe_ids = set(); pdups = 0; pn = 0
with open(f"{d}/branch_probes.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line); pn += 1
        if r["branch_id"] in probe_ids:
            pdups += 1
        probe_ids.add(r["branch_id"])
check(pn == 81664 and pdups == 0, f"branch probes: {pn}, duplicates {pdups}")
check(probe_ids == ids, f"branch probes cover every branch: missing {len(ids - probe_ids)}, extra {len(probe_ids - ids)}")

print("\nALL CHECKS PASSED" if not problems else f"\n{len(problems)} CHECK(S) FAILED")
sys.exit(1 if problems else 0)
