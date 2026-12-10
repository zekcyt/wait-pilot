"""EXPLORATORY follow-up on section 6 (accuracy by state). Not preregistered.
Reads the confirmatory data (pilot problems already excluded via per_fork.csv) and writes
runs/main/analysis/exploratory_accuracy.txt. Cluster bootstrap over problems, 2000 resamples."""
import csv, json, sys
from collections import defaultdict
import numpy as np

# usage (from the repo root): python tools/analysis/exploratory_accuracy.py [run_dir] [branches_file]
# default run_dir runs/main/; reads <run_dir>/analysis/per_fork.csv and <run_dir>/branches.jsonl
ROOT = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else "runs/main/"
OUT = ROOT + "analysis/exploratory_accuracy.txt"
rng = np.random.default_rng(0)
NB = 2000

# fork features from the confirmatory per-fork table
forks = {}
with open(ROOT + "analysis/per_fork.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        forks[r["fork_id"]] = r

# lean pass over branches
agg = defaultdict(lambda: defaultdict(lambda: np.zeros(5)))  # n, strict, trunc, correct_nt, n_nt
with open(ROOT + "branches.jsonl", encoding="utf-8") as f:
    for line in f:
        i = line.find('"output"')
        b = json.loads(line[:i].rstrip(", ") + "}") if i > 0 else json.loads(line)
        if b["fork_id"] not in forks:
            continue
        arm = b["arm"] if b["arm"] == "free" else f"ban_{b['window']}"
        t = bool(b.get("truncated")); c = bool(b.get("correct"))
        a = agg[b["fork_id"]][arm]
        a += [1, c and not t, t, (c and not t), (not t)]

lines = []
def p(s=""):
    print(s); lines.append(s)

def boot(units, values):
    """values: list of (unit, numerator, denominator); stat = sum num / sum den."""
    u_ids = sorted(set(units)); idx = {u: i for i, u in enumerate(u_ids)}
    num = np.zeros(len(u_ids)); den = np.zeros(len(u_ids))
    for u, n_, d_ in values:
        num[idx[u]] += n_; den[idx[u]] += d_
    est = num.sum() / den.sum()
    w = rng.multinomial(len(u_ids), np.ones(len(u_ids)) / len(u_ids), size=NB)
    bs = (w @ num) / (w @ den)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def boot_contrast(vals_a, vals_b):
    """difference of two ratio stats, same problem resample."""
    u_ids = sorted({v[0] for v in vals_a + vals_b}); idx = {u: i for i, u in enumerate(u_ids)}
    arrs = []
    for vals in (vals_a, vals_b):
        num = np.zeros(len(u_ids)); den = np.zeros(len(u_ids))
        for u, n_, d_ in vals:
            num[idx[u]] += n_; den[idx[u]] += d_
        arrs.append((num, den))
    est = arrs[0][0].sum() / arrs[0][1].sum() - arrs[1][0].sum() / arrs[1][1].sum()
    w = rng.multinomial(len(u_ids), np.ones(len(u_ids)) / len(u_ids), size=NB)
    bs = (w @ arrs[0][0]) / (w @ arrs[0][1]) - (w @ arrs[1][0]) / (w @ arrs[1][1])
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def f3(e, scale=100, unit=" pts"):
    return f"{e[0]*scale:+.2f}{unit} [{e[1]*scale:+.2f}, {e[2]*scale:+.2f}]"

def per_fork(fid, arm, k):
    a = agg[fid].get(arm)
    if a is None or a[0] == 0:
        return None
    n, strict, trunc, cnt, nnt = a
    return {"acc": strict / n, "trunc": trunc / n, "acc_nt": (cnt / nnt) if nnt else None}[k]

def diff_vals(fids, arm, k):
    out = []
    for fid in fids:
        x = per_fork(fid, arm, k); y = per_fork(fid, "free", k)
        if x is None or y is None:
            continue
        out.append((forks[fid]["unique_id"], x - y, 1.0))
    return out

def level_vals(fids, arm, k):
    return [(forks[fid]["unique_id"], per_fork(fid, arm, k), 1.0) for fid in fids
            if per_fork(fid, arm, k) is not None]

marker = [k for k, r in forks.items() if r["is_placebo"] == "False" and "ban_rest" in agg[k]]
placebo = [k for k, r in forks.items() if r["is_placebo"] == "True" and "ban_rest" in agg[k]]
G = lambda fids, g: [k for k in fids if forks[k]["group"] == g]

p("EXPLORATORY: accuracy by state, follow-up on report section 6. NOT preregistered.")
p(f"Intervals: 95%, cluster bootstrap over problems ({NB} resamples). Accuracy is strict (truncated = incorrect).")
p("")
s_vals = np.array([float(forks[k]["s"]) for k in marker])
p(f"A. Distribution of s on marker forks (n={len(marker)}): s=0 {np.mean(s_vals==0):.0%}, "
  f"0<s<0.5 {np.mean((s_vals>0)&(s_vals<0.5)):.0%}, s=0.5 {np.mean(s_vals==0.5):.0%}, "
  f"0.5<s<1 {np.mean((s_vals>0.5)&(s_vals<1)):.0%}, s=1 {np.mean(s_vals==1):.0%}")
p("")
p("B. Levels by group, marker forks, rest-of-trace ban vs free")
for g in ("below", "above"):
    fids = G(marker, g)
    p(f"   s {g:5s} n={len(fids)}")
    for k, lab in (("acc", "accuracy"), ("trunc", "truncated"), ("acc_nt", "acc. among non-truncated")):

        e_f = boot([forks[x]["unique_id"] for x in fids], level_vals(fids, "free", k))
        e_b = boot([forks[x]["unique_id"] for x in fids], level_vals(fids, "ban_rest", k))
        d = boot([forks[x]["unique_id"] for x in fids], diff_vals(fids, "ban_rest", k))
        p(f"      {lab:26s} free {e_f[0]*100:5.1f}%  ban {e_b[0]*100:5.1f}%  change {f3(d)}")
p("")
p("C. Below minus above, change from the ban, marker forks")
for k, lab in (("acc", "accuracy (strict, = report sec. 6)"), ("trunc", "truncation rate"),
               ("acc_nt", "accuracy, non-truncated only")):
    p(f"   {lab:36s} {f3(boot_contrast(diff_vals(G(marker,'below'),'ban_rest',k), diff_vals(G(marker,'above'),'ban_rest',k)))}")
p("")
p("D. Placebo control: matched ordinary word banned for the rest of the trace")
for g in ("below", "above"):
    fids = G(placebo, g)
    d = boot([forks[x]["unique_id"] for x in fids], diff_vals(fids, "ban_rest", "acc"))
    p(f"   s {g:5s} n={len(fids):5d}  accuracy change {f3(d)}")
p(f"   below minus above: {f3(boot_contrast(diff_vals(G(placebo,'below'),'ban_rest','acc'), diff_vals(G(placebo,'above'),'ban_rest','acc')))}")
p("")
p("E. Short ban windows (25% subset), accuracy change by group")
for arm in ("ban_token", "ban_sentence", "ban_rest"):
    sub = [k for k in marker if arm in agg[k] and "ban_token" in agg[k] and "ban_sentence" in agg[k]]
    if not sub:
        p("   (no forks with the short ban windows in this run)"); break
    res = []
    for g in ("below", "above"):
        fids = G(sub, g)
        d = boot([forks[x]["unique_id"] for x in fids], diff_vals(fids, arm, "acc"))
        res.append(f"{g} {f3(d)}")
    c = boot_contrast(diff_vals(G(sub,'below'),arm,'acc'), diff_vals(G(sub,'above'),arm,'acc'))
    p(f"   {arm:12s} {res[0]}   {res[1]}   below-above {f3(c)}")
p("")
p("F. By MATH level, below minus above, accuracy change (marker forks)")
for lv in ("1", "2", "3", "4", "5"):
    fl = [k for k in marker if forks[k]["level"] == lv]
    nb, na = len(G(fl, "below")), len(G(fl, "above"))
    if nb < 20 or na < 20:
        p(f"   level {lv}: below n={nb}, above n={na} (too few to compare)"); continue
    c = boot_contrast(diff_vals(G(fl,'below'),'ban_rest','acc'), diff_vals(G(fl,'above'),'ban_rest','acc'))
    p(f"   level {lv}: below n={nb:4d} above n={na:4d}  {f3(c)}")
p("")
p("G. Problems: how many contribute below-group forks, and how concentrated is the loss")
fb = G(marker, "below")
per_prob = defaultdict(list)
for k in fb:
    per_prob[forks[k]["unique_id"]].append(per_fork(k, "ban_rest", "acc") - per_fork(k, "free", "acc"))
tot = np.array([np.sum(v) for v in per_prob.values()])
order = np.sort(tot)
p(f"   below-group forks come from {len(per_prob)} problems; total accuracy change summed over forks {tot.sum():+.1f} fork-units")
p(f"   the 10 most negative problems sum to {order[:10].sum():+.1f}; the 10 most positive to {order[-10:].sum():+.1f}")
p(f"   problems with net loss {np.sum(tot<0)}, net gain {np.sum(tot>0)}, zero {np.sum(tot==0)}")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
