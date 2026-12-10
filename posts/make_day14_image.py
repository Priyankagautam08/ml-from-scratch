"""Day 14 post image: Project 2, one tree vs a random forest vs gradient boosting on the credit data.

    python posts/make_day14_image.py path/to/cs-training.csv
Also writes the same figure to notes/figures/tree_ensembles/01_overview.png.
Runs the whole project (about the same time as projects/tree_ensembles.py).
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "projects"))
from tree_ensembles import run  # noqa: E402

BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


R = run(sys.argv[1], verbose=False)
yte = R["Y"][2]; P = R["P"]

fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 14 / 30  ·  Project 2: one tree vs forest vs boosting", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Same 150,000 borrowers as Day 7. All three tree models written from scratch on one NumPy tree builder.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.198, 0.64, 0.13
xs = [0.05 + i * (W + 0.048) for i in range(4)]

# 1. one tree: depth
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · One tree overfits fast", C)
dep = np.array(R["depth"])
ax.plot(dep[:, 0], dep[:, 2], "o-", color=MUTED, lw=2, ms=4, label="train")
ax.plot(dep[:, 0], dep[:, 3], "o-", color=C, lw=2.4, ms=4.5, label="validation")
b = int(np.argmax(dep[:, 3]))
ax.plot(dep[b, 0], dep[b, 3], "o", color=A, ms=9)
ax.text(1.5, 0.915, f"best: depth {int(dep[b, 0])}\nvalidation AUC {dep[b, 3]:.3f}", color=A, fontsize=9)
ax.set_xlabel("tree depth", color=MUTED); ax.set_ylabel("ROC-AUC", color=MUTED, labelpad=2)
ax.set_ylim(0.6, 1.01); ax.legend(loc="lower right", **LEG)

# 2. forest: OOB AUC vs trees
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Forest: more trees never hurt", B)
oc = np.array(R["oob_curve"])
ax.plot(oc[:, 0], oc[:, 1], "o-", color=B, lw=2.4, ms=4.5, label="forest, out-of-bag")
ax.axhline(dep[b, 3], color=C, ls="--", lw=1.2, label=f"best single tree (val)")
ax.set_xscale("log"); ax.set_xlabel("number of trees", color=MUTED); ax.set_ylabel("ROC-AUC", color=MUTED, labelpad=2)
ax.text(oc[-1, 0], oc[-1, 1] + 0.006, f"{oc[-1, 1]:.3f}", color=B, fontsize=9.5, ha="right")
ax.text(0.04, 0.05, f"deep trees (min leaf {R['rf_ml']}),\n{R['rf_mf']} random features per split", color=MUTED,
        fontsize=8.5, transform=ax.transAxes)
lo = min(oc[:, 1].min(), dep[b, 3]); ax.set_ylim(lo - 0.02, oc[:, 1].max() + 0.02)
ax.legend(loc="center right", **LEG)

# 3. boosting: validation log loss vs trees
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Boosting: stop early", D)
cols = {1: MUTED, 3: D, 8: A}
for dpt, colr in cols.items():
    cv = R["gb_curves"][(dpt, 0.1)]
    ax.plot(np.arange(1, len(cv) + 1), cv, color=colr, lw=2.2, label=f"depth {dpt}")
    m = int(np.argmin(cv)); ax.plot(m + 1, cv[m], "o", color=colr, ms=7)
ax.set_ylim(0.170, 0.200); ax.set_xlabel("number of trees (learning rate 0.1)", color=MUTED)
ax.set_ylabel("validation log loss", color=MUTED, labelpad=2)
ax.text(0.16, 0.80, "dots: where to stop", color=INK, fontsize=9, transform=ax.transAxes)
ax.legend(loc="upper right", **LEG)

# 4. test AUC
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Trees skip the cleaning", A)
lab = ["logistic,\nraw data", "logistic\n(Day 7)", "one tree", "random\nforest", "boosting", "boosting,\nraw data"]
au = [R["raw"]["logistic"]] + [roc_auc_score(yte, P[k]) for k in ("logistic (Day 7)", "one tree", "random forest", "gradient boosting")] \
     + [R["raw"]["boosting"]]
cl = [MUTED, "#CBD5E1", C, B, D, D]
ax.barh(np.arange(6)[::-1], au, color=cl, height=0.6)
for i, v in enumerate(au):
    ax.text(v + 0.004, 5 - i, f"{v:.3f}", color=INK, fontsize=9.5, va="center")
ax.set_yticks(np.arange(6)[::-1]); ax.set_yticklabels(lab, fontsize=8.5); ax.set_xlim(0.5, 0.95)
ax.set_xlabel("test ROC-AUC", color=MUTED)

fig.text(0.035, 0.035, "Kaggle 'Give Me Some Credit': 90,000 train / 30,000 validation / 30,000 test, same split as Day 7  ·  "
         "github.com/Priyankagautam08/ml-from-scratch", color=MUTED, fontsize=10)
out = os.path.join(HERE, "day14_tree_ensembles.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "tree_ensembles"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
