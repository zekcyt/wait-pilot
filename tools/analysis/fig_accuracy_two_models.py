"""Exploratory figure: accuracy change from the rest-of-trace ban, by state, Llama-8B vs Qwen-7B.

Values are copied from the exploratory_accuracy.txt outputs (sections B):
  runs/main/analysis, runs/llama_subset100/analysis, runs/qwen7b/analysis.
Usage: python tools/analysis/fig_accuracy_two_models.py OUT.png
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (point, low, high) in accuracy points; groups: below, above
DATA = {
    "strict": {
        "Llama-8B, 400 problems": [(-2.30, -3.19, -1.40), (+0.79, +0.32, +1.30)],
        "Llama-8B, same 100":     [(-3.18, -5.89, -0.94), (+0.51, -0.60, +1.65)],
        "Qwen-7B, 100 problems":  [(+0.41, -0.86, +1.77), (+0.71, -0.12, +1.82)],
    },
    "finished": {
        "Llama-8B, 400 problems": [(-4.14, -5.16, -3.14), (+0.02, -0.32, +0.37)],
        "Llama-8B, same 100":     [(-4.12, -6.79, -1.85), (-0.18, -1.26, +0.83)],
        "Qwen-7B, 100 problems":  [(-1.36, -2.74, -0.16), (-0.16, -0.60, +0.25)],
    },
}
COLORS = ["#2b6cb0", "#90b4dd", "#c05621"]
TITLES = {"strict": "All continuations (truncated = incorrect)",
          "finished": "Finished continuations only"}

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, dpi=200)
for ax, key in zip(axes, ["strict", "finished"]):
    for j, (label, vals) in enumerate(DATA[key].items()):
        for g, (p, lo, hi) in enumerate(vals):
            x = g + (j - 1) * 0.25
            ax.bar(x, p, width=0.23, color=COLORS[j], label=label if g == 0 else None)
            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], color="black", capsize=3, lw=1)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["wrong state (s < 0.5)", "right state (s > 0.5)"])
    ax.set_title(TITLES[key], fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("accuracy change from the ban (points)")
axes[1].legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(sys.argv[1])
print("wrote", sys.argv[1])
