"""
analyze.py - effect estimates from branch runs (runs locally, no GPU).

    python -m waitpilot.analyze --forks runs/main/forks.jsonl,runs/main/placebo.jsonl \
        --branches runs/main/branches.jsonl --branch-probes runs/main/branch_probes.jsonl \
        --out-dir runs/main/analysis --label confirmatory

The analysis follows docs/preregistration_v2.md (tag prereg-v2). For one fork,
tau = mean(outcome | ban from the fork to the end) - mean(outcome | free) over its K
continuations. The primary outcome is the number of tokens after the fork on a log scale,
so tau is a log ratio: tau = -0.2 means the ban makes the rest of the trace about 18%
shorter. Truncated continuations count as incorrect and their length is the cap.

Report sections:
  1. Primary: slope of tau (log tokens, rest-of-trace ban) on state s, adjusted for fork
     position (log prefix length) and the baseline trace's remaining length (log tokens
     left after the fork). Also unadjusted, and with each problem weighted equally.
  2. Smallest effect of interest: the relative length cut (share of the remaining trace
     removed) below vs above 0.5 and its fitted change across s from 0 to 1, judged
     against 5 percentage points.
  3. Groups below / at / above 0.5, with the 15% rule for the group contrasts.
  4. Later markers only (first marker excluded).
  5. Specificity: marker ban-rest minus placebo ban-rest (matched ordinary word).
     For older runs, also the one-token marker vs placebo comparison.
  6. Accuracy: the same slope and group analyses.
  7. Other outcomes: tokens after the first correct answer, re-check follows.
  8. Difficulty: the ban effect by MATH level and its slope on level.
  9. Dose-response: the ban effect against p_wait (probability of the marker at the fork).
 10. Ban windows (one token, next sentence, rest) on the subset, and absorption.
 11. By marker kind.
 12. Spread of tau across forks vs sampling noise, and shrunken per-fork scores.
 13. Sensitivity: the primary estimand with truncated continuations excluded.
 14. Mixed models: linear on log tokens, logistic on accuracy (needs statsmodels).
 15. Reliability of s (split-half over the probes).
Every interval is a 95% percentile interval from resampling whole problems, unless a
section says otherwise.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

CUT = 0.5
MIN_GROUP_SHARE = 0.15      # preregistration v2: below and above each at least 15%
SESOI = 0.05                # smallest effect of interest: 5 points in the relative cut
COVARS = ("log_pos", "log_rem")
OUTCOMES = {                # name -> branch record field (derived fields are set below)
    "log_len": "log_len",               # primary: log tokens after the fork
    "cont_len": "n_tokens_continuation",
    "correct": "correct_strict",        # truncated = incorrect
    "recheck": "recheck_follows",
    "after_first_correct": "tokens_after_first_correct",   # from branch probes
}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_many(paths):
    out = []
    for p in paths.split(","):
        if p.strip():
            out += load_jsonl(p.strip())
    return out


def group_of(s):
    return "below" if s < CUT else "at" if s == CUT else "above"


# --- per-fork table ------------------------------------------------------------------------

def arm_name(b):
    return "free" if b["arm"] == "free" else f"ban_{b['window']}"


def per_fork_table(forks, branches, probes, exclude_truncated=False):
    """One row per fork: features plus, per arm, mean / variance / n of every outcome."""
    after = {p["branch_id"]: p.get("tokens_after_first_correct") for p in probes}
    by_fork = defaultdict(lambda: defaultdict(list))
    for b in branches:
        if exclude_truncated and b.get("truncated"):
            continue
        b = dict(b)
        b["tokens_after_first_correct"] = after.get(b["branch_id"])
        b["log_len"] = math.log(max(1, b["n_tokens_continuation"]))
        b["correct_strict"] = bool(b.get("correct")) and not b.get("truncated")
        by_fork[b["fork_id"]][arm_name(b)].append(b)

    rows = []
    for f in forks:
        arms = by_fork.get(f["fork_id"])
        if not arms or "free" not in arms or f.get("s") is None:
            continue
        pos = f["prefix_len_output"]
        rem = f.get("baseline_n_tokens", pos + 1) - pos
        row = {
            "fork_id": f["fork_id"], "unique_id": f["unique_id"], "seed": f["seed"],
            "level": f["level"], "s": f["s"], "group": group_of(f["s"]),
            "pos": pos, "log_pos": math.log(max(1, pos)),
            "rem": rem, "log_rem": math.log(max(1, rem)),
            "is_first_marker": bool(f.get("is_first_marker")),
            "is_placebo": bool(f.get("is_placebo")),
            "matched_fork_id": f.get("matched_fork_id"),
            "marker_kind": f.get("marker_kind"), "p_marker": f.get("p_marker"),
            "arms": {},
        }
        for arm, bs in arms.items():
            stats = {"n": len(bs),
                     "truncated": sum(bool(b.get("truncated")) for b in bs),
                     "subs_per_1k": 1000 * sum(sum(b["substitute_counts"].values()) for b in bs)
                     / max(1, sum(b["n_tokens_continuation"] for b in bs))}
            for name, fld in OUTCOMES.items():
                vals = [float(b[fld]) for b in bs if b.get(fld) is not None]
                stats[name] = (float(np.mean(vals)) if vals else None,
                               float(np.var(vals, ddof=1)) if len(vals) > 1 else None,
                               len(vals))
            row["arms"][arm] = stats
        rows.append(row)
    return rows


def tau(row, outcome, arm):
    """(effect, sampling variance) of `arm` vs free for one fork, or None."""
    a, f = row["arms"].get(arm), row["arms"].get("free")
    if not a or not f or a[outcome][0] is None or f[outcome][0] is None:
        return None
    (ma, va, na), (mf, vf, nf) = a[outcome], f[outcome]
    var = ((va or 0) / max(na, 1)) + ((vf or 0) / max(nf, 1))
    return ma - mf, var


def rel_cut(row, arm="ban_rest"):
    """Relative change in tokens after the fork: mean(ban) / mean(free) - 1.
    -0.15 means the ban removes 15% of the remaining trace."""
    a, f = row["arms"].get(arm), row["arms"].get("free")
    if not a or not f or not f["cont_len"][0]:
        return None
    return a["cont_len"][0] / f["cont_len"][0] - 1


# Value functions: row -> float or None.
def v_tau(outcome, arm="ban_rest"):
    def v(r):
        t = tau(r, outcome, arm)
        return t[0] if t else None
    return v


def v_rel(arm="ban_rest"):
    return lambda r: rel_cut(r, arm)


# --- estimators ------------------------------------------------------------------------------

def ols(y, X, w=None):
    X = np.column_stack([np.ones(len(y))] + list(X))
    if w is not None:
        sw = np.sqrt(np.asarray(w))
        coef, *_ = np.linalg.lstsq(X * sw[:, None], np.asarray(y) * sw, rcond=None)
    else:
        coef, *_ = np.linalg.lstsq(X, np.asarray(y), rcond=None)
    return coef


class Boot:
    """Cluster bootstrap over problems: resample unique_id with replacement."""

    def __init__(self, n_boot, seed=0):
        self.n_boot, self.seed = n_boot, seed

    def ci(self, units, stat):
        """units: list of (cluster_id, item). stat: list of items -> float or None."""
        rng = np.random.default_rng(self.seed)     # same resamples for every statistic
        clusters = defaultdict(list)
        for cid, item in units:
            clusters[cid].append(item)
        ids = list(clusters)
        point = stat([it for _, it in units])
        if point is None or len(ids) < 2:
            return point, None, None
        vals = []
        for _ in range(self.n_boot):
            pick = rng.integers(0, len(ids), len(ids))
            sample = [it for i in pick for it in clusters[ids[i]]]
            v = stat(sample)
            if v is not None and np.isfinite(v):
                vals.append(v)
        if len(vals) < 50:
            return point, None, None
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return point, float(lo), float(hi)


def slope_on(value, x="s", covars=COVARS, weighted=False):
    """OLS coefficient of `x` in value ~ x + covars over the items."""
    def stat(rows):
        pts = [(value(r), r) for r in rows]
        pts = [(y, r) for y, r in pts if y is not None and r.get(x) is not None
               and all(r.get(c) is not None for c in covars)]
        if len(pts) < 5 or len({r[x] for _, r in pts}) < 2:
            return None
        y = [v for v, _ in pts]
        X = [[r[x] for _, r in pts]] + [[r[c] for _, r in pts] for c in covars]
        w = None
        if weighted:          # each problem counts equally
            cnt = defaultdict(int)
            for _, r in pts:
                cnt[r["unique_id"]] += 1
            w = [1 / cnt[r["unique_id"]] for _, r in pts]
        return float(ols(y, X, w)[1])
    return stat


def mean_of(value, weighted=False):
    def stat(rows):
        pts = [(value(r), r) for r in rows]
        pts = [(y, r) for y, r in pts if y is not None]
        if not pts:
            return None
        if not weighted:
            return float(np.mean([y for y, _ in pts]))
        by = defaultdict(list)
        for y, r in pts:
            by[r["unique_id"]].append(y)
        return float(np.mean([np.mean(v) for v in by.values()]))
    return stat


def contrast(value):
    """mean(value | s below 0.5) - mean(value | s above 0.5)."""
    def stat(rows):
        lo = [value(r) for r in rows if r["group"] == "below"]
        hi = [value(r) for r in rows if r["group"] == "above"]
        lo = [v for v in lo if v is not None]
        hi = [v for v in hi if v is not None]
        return float(np.mean(lo) - np.mean(hi)) if lo and hi else None
    return stat


def fmt(est, unit="", scale=1.0, digits=3):
    point, lo, hi = est
    if point is None:
        return "n/a"
    g = f"+.{digits}g"
    if lo is None:
        return f"{point * scale:{g}}{unit} (no CI)"
    return f"{point * scale:{g}}{unit}  [{lo * scale:{g}}, {hi * scale:{g}}]"


def pct(est):
    """A relative change (0.12) as percent, or a log ratio as % change."""
    return fmt(est, "%", 100, 3)


def log_as_pct(est):
    point, lo, hi = est
    tr = (lambda v: None if v is None else math.expm1(v))
    return pct((tr(point), tr(lo), tr(hi)))


def sesoi_verdict(est, sesoi=SESOI):
    """Preregistration v2: 'no dependence on state' only if the 95% interval lies inside
    +/- the smallest effect of interest; otherwise inconclusive, unless the whole
    interval lies beyond it."""
    point, lo, hi = est
    if lo is None:
        return "no interval: not judged"
    if -sesoi < lo and hi < sesoi:
        return f"NO DEPENDENCE ON STATE (95% interval inside +/-{100 * sesoi:.0f} points)"
    if lo >= sesoi or hi <= -sesoi:
        return (f"DEPENDENCE OF AT LEAST {100 * sesoi:.0f} POINTS (95% interval beyond "
                f"+/-{100 * sesoi:.0f})")
    zero = "excludes 0" if lo > 0 or hi < 0 else "includes 0"
    return f"INCONCLUSIVE (interval reaches {100 * sesoi:.0f} points or more; {zero})"


# --- report ----------------------------------------------------------------------------------

def report(rows, boot, label, out_dir, rows_no_trunc=None, branches=None):
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    markers = [r for r in rows if not r["is_placebo"]]
    placebos = {r["matched_fork_id"]: r for r in rows if r["is_placebo"]}
    units = [(r["unique_id"], r) for r in markers]
    summary = {"label": label, "preregistration": "prereg-v2",
               "n_marker_forks": len(markers), "n_placebo_forks": len(placebos),
               "n_problems": len({r["unique_id"] for r in markers})}
    lt = v_tau("log_len")
    rc = v_rel()

    p(f"=== analyze.py  ({label}) ===")
    p(f"{len(markers)} marker forks with branches, {len(placebos)} placebo forks, "
      f"{summary['n_problems']} problems. Intervals: 95%, cluster bootstrap over problems "
      f"({boot.n_boot} resamples).")
    p(f"arms on marker forks: {sorted({a for r in markers for a in r['arms']})}; "
      f"on placebo forks: {sorted({a for r in placebos.values() for a in r['arms']})}")
    trunc = sum(r["arms"][a]["truncated"] for r in rows for a in r["arms"])
    p(f"continuations at the token cap: {trunc} (counted as incorrect; their length is "
      f"the cap)")
    p("Outcome: tokens after the fork on a log scale. tau is a log ratio; it is also shown "
      "as % change in tokens.")

    p("\n1. PRIMARY  slope of tau (log tokens, rest-of-trace ban) on state s")
    est = boot.ci(units, slope_on(lt))
    summary["primary_slope_log"] = est
    p(f"   adjusted for log position and log remaining length:  {fmt(est)}"
      f"   (= {log_as_pct(est)} in tokens from s=0 to s=1)")
    p(f"   adjusted for log position only (v1-style):           "
      f"{fmt(boot.ci(units, slope_on(lt, covars=('log_pos',))))}")
    p(f"   no covariates:                                       "
      f"{fmt(boot.ci(units, slope_on(lt, covars=())))}")
    est_w = boot.ci(units, slope_on(lt, weighted=True))
    summary["primary_slope_log_per_problem"] = est_w
    p(f"   each problem weighted equally (check):               {fmt(est_w)}")
    est_m = boot.ci(units, mean_of(lt))
    summary["mean_tau_log"] = est_m
    p(f"   mean effect of the ban, all forks:                   {fmt(est_m)}"
      f"   (= {log_as_pct(est_m)} tokens)")
    p("   (H1 predicts a negative slope: the ban saves more when the answer is already "
      "right.)")

    p(f"\n2. SMALLEST EFFECT OF INTEREST  relative length cut, judged against "
      f"{100 * SESOI:.0f} percentage points")
    est_c = boot.ci(units, contrast(rc))
    est_f = boot.ci(units, slope_on(rc))
    summary["rel_cut_below_minus_above"] = {"est": est_c, "verdict": sesoi_verdict(est_c)}
    summary["rel_cut_fitted_change_s0_to_s1"] = {"est": est_f, "verdict": sesoi_verdict(est_f)}
    p(f"   mean relative change, all forks:      {pct(boot.ci(units, mean_of(rc)))}")
    p(f"   below minus above:                    {fmt(est_c, ' pts', 100)}")
    p(f"      -> {sesoi_verdict(est_c)}")
    p(f"   fitted change from s=0 to s=1 (+cov): {fmt(est_f, ' pts', 100)}")
    p(f"      -> {sesoi_verdict(est_f)}")

    p("\n3. GROUPS  rest-of-trace ban by state")
    n_all = len(markers)
    shares = {g: sum(r["group"] == g for r in markers) / max(1, n_all)
              for g in ("below", "at", "above")}
    summary["group_shares"] = shares
    for g in ("below", "at", "above"):
        sub = [(u, r) for u, r in units if r["group"] == g]
        e_log, e_rel = boot.ci(sub, mean_of(lt)), boot.ci(sub, mean_of(rc))
        summary[f"group_{g}"] = {"n": len(sub), "tau_log": e_log, "rel_cut": e_rel}
        p(f"   s {g:<6} n={len(sub):>5} ({shares[g]:>4.0%})   tau {fmt(e_log)}   "
          f"relative {pct(e_rel)}")
    est = boot.ci(units, contrast(lt))
    summary["contrast_below_minus_above_log"] = est
    p(f"   below minus above (tau):  {fmt(est)}")
    small = [g for g in ("below", "above") if shares[g] < MIN_GROUP_SHARE]
    summary["group_contrasts_descriptive_only"] = bool(small)
    if small:
        p(f"   NOTE: {small} hold(s) less than {MIN_GROUP_SHARE:.0%} of forks. Per "
          f"prereg-v2 the group contrasts are descriptive only; the slope stays primary.")
    p("   (the 'at 0.5' group is reported, not interpreted)")

    p("\n4. LATER MARKERS ONLY  (first marker in each trace excluded)")
    later = [(u, r) for u, r in units if not r["is_first_marker"]]
    e_c, e_s = boot.ci(later, contrast(lt)), boot.ci(later, slope_on(lt))
    summary["later_contrast_log"], summary["later_slope_log"] = e_c, e_s
    p(f"   n={len(later)}   below minus above: {fmt(e_c)}")
    p(f"            slope on s (+covariates): {fmt(e_s)}")

    p("\n5. SPECIFICITY  marker ban minus matched placebo-word ban")
    for arm, what in (("ban_rest", "rest of trace (prereg-v2 specificity check)"),
                      ("ban_token", "one token (pilot comparison)")):
        pairs = []
        for r in markers:
            pl = placebos.get(r["fork_id"])
            tm = tau(r, "log_len", arm)
            tp = tau(pl, "log_len", arm) if pl else None
            if tm and tp:
                pairs.append((r["unique_id"], {**r, "pair": tm[0] - tp[0],
                                               "tm": tm[0], "tp": tp[0]}))
        if not pairs:
            p(f"   {what}: no paired branches")
            continue
        items = [x for _, x in pairs]
        e_d = boot.ci(pairs, mean_of(lambda r: r["pair"]))
        e_s = boot.ci(pairs, slope_on(lambda r: r["pair"]))
        summary[f"specificity_{arm}"] = {"n": len(pairs), "difference": e_d, "slope": e_s}
        p(f"   {what}, n={len(pairs)}")
        p(f"      marker {np.mean([x['tm'] for x in items]):+.3g}   placebo "
          f"{np.mean([x['tp'] for x in items]):+.3g}   difference {fmt(e_d)}"
          f"   (= {log_as_pct(e_d)})")
        p(f"      slope of the difference on s (+covariates): {fmt(e_s)}")
    gaps = [placebos[r["fork_id"]].get("match_p_gap") for r in markers
            if r["fork_id"] in placebos]
    gaps = [g for g in gaps if g is not None]
    if gaps:
        p(f"   placebo match quality: median |p_word - p_marker| = {np.median(gaps):.2f} "
          f"(max {max(gaps):.2f})")

    p("\n6. ACCURACY  (truncated = incorrect), rest-of-trace ban")
    acc = v_tau("correct")
    e_m, e_s = boot.ci(units, mean_of(acc)), boot.ci(units, slope_on(acc))
    e_c = boot.ci(units, contrast(acc))
    summary["accuracy"] = {"mean": e_m, "slope": e_s, "contrast": e_c}
    p(f"   mean change:            {fmt(e_m, ' pts', 100)}")
    p(f"   slope on s (+cov):      {fmt(e_s, ' pts', 100)}")
    p(f"   below minus above:      {fmt(e_c, ' pts', 100)}")
    for g in ("below", "at", "above"):
        sub = [(u, r) for u, r in units if r["group"] == g]
        p(f"   s {g:<6} n={len(sub):>5}   {fmt(boot.ci(sub, mean_of(acc)), ' pts', 100)}")

    p("\n7. OTHER OUTCOMES  (rest-of-trace ban)")
    for outcome, unit, scale in (("after_first_correct", " tok", 1), ("recheck", " pts", 100)):
        v = v_tau(outcome)
        e_m, e_c = boot.ci(units, mean_of(v)), boot.ci(units, contrast(v))
        summary[f"other_{outcome}"] = {"mean": e_m, "contrast": e_c}
        p(f"   {outcome:<20} mean {fmt(e_m, unit, scale)}   below-above "
          f"{fmt(e_c, unit, scale)}")
    if not any(r["arms"]["free"]["after_first_correct"][2] for r in markers):
        p("   (tokens after the first correct answer: no --branch-probes given)")

    p("\n8. DIFFICULTY  ban effect by MATH level")
    e_l = boot.ci(units, slope_on(lt, x="level"))
    summary["level_slope_log"] = e_l
    for lv in sorted({r["level"] for r in markers}):
        sub = [(u, r) for u, r in units if r["level"] == lv]
        a_f = np.mean([r["arms"]["free"]["correct"][0] for _, r in sub])
        a_b = np.mean([r["arms"]["ban_rest"]["correct"][0] for _, r in sub
                       if "ban_rest" in r["arms"]] or [np.nan])
        p(f"   level {lv}  n={len(sub):>5}   relative {pct(boot.ci(sub, mean_of(rc)))}   "
          f"accuracy free {a_f:.3f} ban {a_b:.3f}")
    p(f"   slope of tau on level (+covariates): {fmt(e_l)} per level")

    p("\n9. DOSE-RESPONSE  ban effect against p_wait at the fork")
    e_p = boot.ci(units, slope_on(lt, x="p_marker"))
    summary["p_wait_slope_log"] = e_p
    p(f"   slope of tau on p_wait (+covariates): {fmt(e_p)}  (per unit of probability)")
    qs = np.quantile([r["p_marker"] for r in markers if r["p_marker"] is not None],
                     [1 / 3, 2 / 3]) if markers else [0, 0]
    for lo_, hi_, name in ((-1, qs[0], "low"), (qs[0], qs[1], "mid"), (qs[1], 2, "high")):
        sub = [(u, r) for u, r in units if r["p_marker"] is not None
               and lo_ < r["p_marker"] <= hi_]
        p(f"   p_wait {name:<4} n={len(sub):>5}   relative {pct(boot.ci(sub, mean_of(rc)))}")

    p("\n10. BAN WINDOWS  on the subset of forks with every window")
    windows = ("ban_token", "ban_sentence", "ban_rest")
    sub_rows = [r for r in markers if all(w in r["arms"] for w in windows)]
    sub = [(r["unique_id"], r) for r in sub_rows]
    p(f"   forks with every window: {len(sub_rows)}")
    for w in windows:
        if sub_rows:
            p(f"   {w:<13} tau {fmt(boot.ci(sub, mean_of(v_tau('log_len', w))))}   "
              f"relative {pct(boot.ci(sub, mean_of(v_rel(w))))}")
    for arm in ("free",) + windows:
        rs = [r["arms"][arm]["recheck"][0] for r in sub_rows]
        subs = [r["arms"][arm]["subs_per_1k"] for r in sub_rows]
        if rs:
            p(f"   {arm:<13} re-check rate {np.mean(rs):.2f}   substitute phrases per 1k "
              f"tokens {np.mean(subs):.2f}")
    free_rate = np.mean([r["arms"]["free"]["recheck"][0] for r in markers])
    rest = [r["arms"]["ban_rest"]["recheck"][0] for r in markers if "ban_rest" in r["arms"]]
    if rest and free_rate > 0:
        ratio = float(np.mean(rest) / free_rate)
        summary["absorption_ratio_rest"] = ratio
        p(f"   absorption ratio, all forks (ban_rest / free re-check rate): {ratio:.2f}  "
          f"(1 = the re-check survives the ban; 0 = it disappears)")

    p("\n11. BY MARKER KIND")
    for kind in sorted({r["marker_kind"] for r in markers if r["marker_kind"]}):
        sub = [(u, r) for u, r in units if r["marker_kind"] == kind]
        p(f"   {kind:<9} n={len(sub):>5}   tau {fmt(boot.ci(sub, mean_of(lt)))}   "
          f"relative {pct(boot.ci(sub, mean_of(rc)))}")

    p("\n12. SPREAD  is the variation in effects across forks more than sampling noise?")
    for outcome in ("log_len", "correct"):
        ts = [tau(r, outcome, "ban_rest") for r in markers]
        ts = [t for t in ts if t is not None]
        if len(ts) > 2:
            obs = float(np.var([t[0] for t in ts], ddof=1))
            noise = float(np.mean([t[1] for t in ts]))
            share = max(0.0, 1 - noise / obs) if obs > 0 else 0.0
            summary[f"spread_{outcome}"] = {"observed_var": obs, "noise_var": noise,
                                            "excess_share": share}
            p(f"   {outcome:<8} observed variance {obs:.4g}, expected from noise "
              f"{noise:.4g}  -> share beyond noise {share:.0%}")
    p("   per-fork shrunken scores (empirical Bayes) are in per_fork.csv "
      "(tau_log_rest_shrunk)")

    p("\n13. SENSITIVITY  primary estimand without truncated continuations")
    if rows_no_trunc is not None:
        u2 = [(r["unique_id"], r) for r in rows_no_trunc if not r["is_placebo"]]
        e = boot.ci(u2, slope_on(lt))
        summary["primary_slope_log_no_truncated"] = e
        p(f"   slope on s (+covariates): {fmt(e)}   (forks: {len(u2)})")

    p("\n14. MIXED MODELS  random intercepts for problem and for trace within problem")
    mm = mixed_models(branches or [], rows)
    summary["mixed_models"] = mm
    for line in mm.get("lines", []):
        p("   " + line)

    p("\n15. RELIABILITY OF s  (split-half over the probes, Spearman-Brown corrected)")
    rel = split_half(markers)
    summary["s_reliability"] = rel
    p(f"   {rel:.2f}" if rel is not None else "   n/a (probe-level data missing)")

    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    return summary


# --- mixed models ---------------------------------------------------------------------------

def mixed_models(branches, rows):
    """Linear mixed model on log tokens and Bayesian logistic mixed model on accuracy,
    free vs rest-of-trace ban on marker forks. Fixed: ban x (s, log position, log
    remaining length). Random intercepts: problem, and trace (problem + seed) within
    problem. Reports the ban x s interaction, which matches the primary estimand."""
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    except ImportError:
        return {"lines": ["statsmodels not installed: skipped "
                          "(pip install statsmodels)"]}
    feats = {r["fork_id"]: r for r in rows if not r["is_placebo"]}
    data = []
    for b in branches:
        r = feats.get(b["fork_id"])
        a = arm_name(b)
        if r is None or a not in ("free", "ban_rest"):
            continue
        data.append({"y": math.log(max(1, b["n_tokens_continuation"])),
                     "correct": int(bool(b.get("correct")) and not b.get("truncated")),
                     "ban": int(a == "ban_rest"), "s": r["s"], "log_pos": r["log_pos"],
                     "log_rem": r["log_rem"], "problem": r["unique_id"],
                     "trace": f"{r['unique_id']}|{r['seed']}"})
    if len(data) < 50:
        return {"lines": ["too few continuations for the mixed models"]}
    df = pd.DataFrame(data)
    out, lines = {}, []
    fixed = "ban * (s + log_pos + log_rem)"
    try:
        m = smf.mixedlm(f"y ~ {fixed}", df, groups="problem",
                        vc_formula={"trace": "0 + C(trace)"}).fit(reml=True)
        ci = m.conf_int().loc["ban:s"]
        out["lmm_ban_x_s"] = (float(m.params["ban:s"]), float(ci[0]), float(ci[1]))
        out["lmm_ban"] = float(m.params["ban"])
        lines.append(f"linear, log tokens: ban x s {fmt(out['lmm_ban_x_s'])}  "
                     f"(Wald 95%; n = {len(df)} continuations)")
    except Exception as e:                     # report, don't crash the whole analysis
        lines.append(f"linear mixed model failed: {e}")
    try:
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g = BinomialBayesMixedGLM.from_formula(
                f"correct ~ {fixed}", {"problem": "0 + C(problem)", "trace": "0 + C(trace)"},
                df).fit_map()
        failed = [w for w in caught if "converge" in str(w.message).lower()]
        names = list(g.model.exog_names)
        i = names.index("ban:s")
        mean, sd = float(g.fe_mean[i]), float(g.fe_sd[i])
        out["glmm_ban_x_s"] = (mean, mean - 1.96 * sd, mean + 1.96 * sd)
        out["glmm_converged"] = not failed
        if failed:
            lines.append("logistic, accuracy: the fit did not converge; not reported. Use "
                         "the bootstrap results in section 6.")
        else:
            lines.append(f"logistic, accuracy: ban x s {fmt(out['glmm_ban_x_s'])} log-odds  "
                         f"(posterior mode +/- 1.96 sd, approximate)")
            lines.append("  with accuracy near 100%, small changes are large in log-odds; "
                         "read it with the bootstrap results in section 6.")
    except Exception as e:
        lines.append(f"logistic mixed model failed: {e}")
    out["lines"] = lines
    return out


_PROBES = {}


def split_half(markers):
    halves = []
    for r in markers:
        pc = _PROBES.get(r["fork_id"])
        if pc and len(pc) >= 4:
            halves.append((np.mean(pc[0::2]), np.mean(pc[1::2])))
    if len(halves) < 10:
        return None
    a, b = np.array(halves).T
    if a.std() == 0 or b.std() == 0:
        return None
    r = float(np.corrcoef(a, b)[0, 1])
    return 2 * r / (1 + r)


def shrunk_scores(markers, outcome="log_len", arm="ban_rest"):
    """Empirical-Bayes shrinkage of per-fork tau toward the mean, using each fork's
    sampling variance and the between-fork variance beyond noise."""
    ts = {r["fork_id"]: tau(r, outcome, arm) for r in markers}
    ts = {k: t for k, t in ts.items() if t is not None}
    if len(ts) < 3:
        return {}
    vals = np.array([t[0] for t in ts.values()])
    mu = float(vals.mean())
    between = max(0.0, float(vals.var(ddof=1)) - float(np.mean([t[1] for t in ts.values()])))
    return {k: mu + (between / (between + v)) * (t - mu) if between + v > 0 else mu
            for k, (t, v) in ts.items()}


# --- outputs ---------------------------------------------------------------------------------

def write_csv(rows, path):
    arms = sorted({a for r in rows for a in r["arms"]})
    cols = ["fork_id", "unique_id", "seed", "level", "is_placebo", "matched_fork_id",
            "marker_kind", "is_first_marker", "pos", "rem", "s", "group", "p_marker"]
    extra = ([f"{a}_{o}" for a in arms for o in OUTCOMES]
             + [f"tau_{o}_{a}" for a in arms if a != "free" for o in OUTCOMES]
             + [f"rel_cut_{a}" for a in arms if a != "free"] + ["tau_log_rest_shrunk"])
    shrunk = shrunk_scores([r for r in rows if not r["is_placebo"]])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + extra)
        for r in rows:
            vals = [r[c] for c in cols]
            for a in arms:
                for o in OUTCOMES:
                    st = r["arms"].get(a)
                    vals.append(st[o][0] if st else None)
            for a in arms:
                if a == "free":
                    continue
                for o in OUTCOMES:
                    t = tau(r, o, a)
                    vals.append(t[0] if t else None)
            for a in arms:
                if a != "free":
                    vals.append(rel_cut(r, a))
            vals.append(shrunk.get(r["fork_id"]))
            w.writerow(vals)


def plots(rows, out_dir, label):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: no figures)")
        return
    rng = np.random.default_rng(1)
    markers = [r for r in rows if not r["is_placebo"]]
    placebos = {r["matched_fork_id"]: r for r in rows if r["is_placebo"]}

    # Figure 1: relative length change vs state, rest-of-trace ban
    pts = [(r["s"], rel_cut(r)) for r in markers]
    pts = [(s, 100 * v) for s, v in pts if v is not None]
    if pts:
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = np.array([s for s, _ in pts]) + rng.uniform(-0.03, 0.03, len(pts))
        ax.scatter(xs, [v for _, v in pts], s=10, alpha=0.4)
        for g, x in (("below", 0.1), ("above", 0.9)):
            vs = [v for s, v in pts if group_of(s) == g]
            if vs:
                ax.errorbar([x], [np.mean(vs)], yerr=[[1.96 * np.std(vs) / math.sqrt(len(vs))]],
                            fmt="o", color="black", capsize=4)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel("state s at the fork (share of probes correct)")
        ax.set_ylabel("change in tokens after the fork (%, ban vs free)")
        ax.set_title(f"Rest-of-trace ban: length change by state ({label})")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_length_vs_state.png"), dpi=150)
        plt.close(fig)

    # Figure 2: marker vs placebo by state group (rest-of-trace ban if run, else one token)
    arm = "ban_rest" if any("ban_rest" in r["arms"] for r in placebos.values()) else "ban_token"
    groups, mk, pl = [], [], []
    for g in ("below", "above"):
        m, q = [], []
        for r in markers:
            if r["group"] == g and r["fork_id"] in placebos:
                a, b = rel_cut(r, arm), rel_cut(placebos[r["fork_id"]], arm)
                if a is not None and b is not None:
                    m.append(100 * a)
                    q.append(100 * b)
        if m:
            groups.append(g)
            mk.append((np.mean(m), 1.96 * np.std(m) / math.sqrt(len(m))))
            pl.append((np.mean(q), 1.96 * np.std(q) / math.sqrt(len(q))))
    if groups:
        fig, ax = plt.subplots(figsize=(5, 4))
        x = np.arange(len(groups))
        ax.bar(x - 0.18, [v for v, _ in mk], 0.36, yerr=[e for _, e in mk], capsize=4,
               label="marker")
        ax.bar(x + 0.18, [v for v, _ in pl], 0.36, yerr=[e for _, e in pl], capsize=4,
               label="placebo word")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(x, [f"s {g} 0.5" for g in groups])
        ax.set_ylabel(f"change in tokens after the fork (%, {arm})")
        ax.set_title(f"Marker vs placebo ({label})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_marker_vs_placebo.png"), dpi=150)
        plt.close(fig)

    # Figure 3: re-check rate by arm (absorption)
    arms = [a for a in ("free", "ban_token", "ban_sentence", "ban_rest")
            if any(a in r["arms"] for r in markers)]
    rates = [np.mean([r["arms"][a]["recheck"][0] for r in markers if a in r["arms"]])
             for a in arms]
    if arms:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(arms, rates)
        ax.set_ylim(0, 1)
        ax.set_ylabel("re-check within 300 chars of the fork")
        ax.set_title(f"Absorption by ban window ({label})")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_absorption.png"), dpi=150)
        plt.close(fig)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--forks", required=True, help="fork file(s), comma-separated")
    ap.add_argument("--branches", required=True, help="branch file(s), comma-separated")
    ap.add_argument("--branch-probes", default="", help="branch probe file(s), optional")
    ap.add_argument("--exclude", default="",
                    help="baseline file(s) whose problems to drop, e.g. the pilot problems "
                         "for the confirmatory analysis")
    ap.add_argument("--out-dir", default="runs/main/analysis")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--label", default="exploratory",
                    help="printed on every output: confirmatory only for the main run's "
                         "400 problems; pilot results are exploratory")
    args = ap.parse_args()

    forks = load_many(args.forks)
    branches = load_many(args.branches)
    probes = load_many(args.branch_probes) if args.branch_probes else []
    if args.exclude:
        skip = {r["unique_id"] for r in load_many(args.exclude)}
        forks = [f for f in forks if f["unique_id"] not in skip]
        print(f"--exclude: dropped forks from {len(skip)} problems")
    for f in forks:
        _PROBES[f["fork_id"]] = f.get("probe_correct")
    os.makedirs(args.out_dir, exist_ok=True)

    rows = per_fork_table(forks, branches, probes)
    if not rows:
        sys.exit("no forks with branches: check that --forks and --branches match")
    rows_nt = per_fork_table(forks, branches, probes, exclude_truncated=True)
    report(rows, Boot(args.boot), args.label, args.out_dir, rows_nt, branches)
    write_csv(rows, os.path.join(args.out_dir, "per_fork.csv"))
    plots(rows, args.out_dir, args.label)
    print(f"\nwritten to {args.out_dir}: report.txt, summary.json, per_fork.csv, figures")


if __name__ == "__main__":
    main()
