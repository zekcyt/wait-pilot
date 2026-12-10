"""EXPLORATORY, not preregistered: Qwen-7B minus Llama-8B on the shared 100 problems, for the R1-R4 statistics.
Cluster bootstrap over problems, resampling the same problems for both models (paired). Point estimates use
the same fork-mean definitions as analyze.py sections 1, 5 and 6 (accuracy change in points)."""
import sys
import numpy as np, pandas as pd

Q = sys.argv[1] if len(sys.argv) > 1 else "runs/qwen7b/analysis/per_fork.csv"
L = sys.argv[2] if len(sys.argv) > 2 else "runs/llama_subset100/analysis/per_fork.csv"
B, rng = 2000, np.random.default_rng(0)

def prep(p):
    d = pd.read_csv(p)
    m = d[~d.is_placebo.astype(bool)].copy()
    pl = d[d.is_placebo.astype(bool)].dropna(subset=["matched_fork_id"]).set_index("matched_fork_id")
    m["spec"] = m.tau_log_len_ban_rest - m.fork_id.map(pl.tau_log_len_ban_rest)
    m["acc"] = 100 * m.tau_correct_ban_rest
    return m

def stats(m):
    b, a = m[m.group == "below"], m[m.group == "above"]
    return np.array([m.tau_log_len_ban_rest.mean(), m.spec.mean(), b.acc.mean() - a.acc.mean(), m.acc.mean()])

q, l = prep(Q), prep(L)
probs = sorted(set(q.unique_id) & set(l.unique_id))
qg, lg = dict(tuple(q.groupby("unique_id"))), dict(tuple(l.groupby("unique_id")))
est = stats(q) - stats(l)
boots = []
for _ in range(B):
    s = rng.choice(probs, len(probs))
    boots.append(stats(pd.concat([qg[p] for p in s])) - stats(pd.concat([lg[p] for p in s])))
lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
names = ["R1 mean tau (log tokens)", "R2 marker minus placebo", "R4 below-minus-above acc change (pts)", "mean acc change (pts)"]
print(__doc__)
print(f"problems: {len(probs)}; Qwen marker forks {len(q)}, Llama marker forks {len(l)}; {B} resamples\n")
print(f"{'statistic':40s} {'Qwen':>9s} {'Llama':>9s} {'Qwen-Llama':>11s}  95% interval")
for n, a, b, e, x, y in zip(names, stats(q), stats(l), est, lo, hi):
    print(f"{n:40s} {a:+9.3f} {b:+9.3f} {e:+11.3f}  [{x:+.3f}, {y:+.3f}]")
