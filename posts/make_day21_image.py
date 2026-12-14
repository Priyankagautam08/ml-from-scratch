"""Day 21 post image: Project 3, PCA + neural network vs SVMs on handwritten digits.

    python posts/make_day21_image.py
Also writes the same figure to notes/figures/digits/01_overview.png.
Runs the whole project (about two and a half minutes).
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "projects"))
from digits import KS, run  # noqa: E402

BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


R = run(verbose=False)
X, y = R["X"], R["y"]
fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 21 / 30  ·  Project 3: reading handwritten digits", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "1,797 small images. Linear SVM, RBF SVM, PCA and a neural network, all written from scratch in NumPy.", color=MUTED, fontsize=13)
W, H, Y0 = 0.198, 0.64, 0.13
xs = [0.05 + i * (W + 0.048) for i in range(4)]

# 1. test accuracy, 10 random splits
ax = fig.add_axes([xs[0] + 0.03, Y0, W - 0.03, H]); style(ax, "1 · Who wins?", D)
cols = dict(zip(R["test"], (D, B, A, C, INK)))
for i, (m, v) in enumerate(R["test"].items()):
    v = np.array(v) * 100
    ax.scatter(v, i + np.linspace(-0.16, 0.16, len(v)), color=cols[m], s=22, alpha=0.65, lw=0)
    ax.plot([v.mean()] * 2, [i - 0.27, i + 0.27], color=cols[m], lw=3)
    ax.text(v.mean(), i - 0.33, f"{v.mean():.1f}%", color=INK, fontsize=9.5, ha="center")
ax.set_yticks(range(5)); ax.set_yticklabels([m.replace(" SVM", "\nSVM").replace("+ network", "+\nnetwork") for m in R["test"]], fontsize=8.5)
ax.set_ylim(4.6, -0.7); ax.set_xlim(94.5, 100.5); ax.set_xlabel("test accuracy, % (10 random splits)", color=MUTED)

# 2. accuracy vs components
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Twenty numbers do it", C)
for m, col in (("PCA + RBF SVM", B), ("PCA + network", A)):
    ax.plot(KS, 100 * np.mean(R["by_k"][m], axis=0), "o-", color=col, lw=2.4, ms=5, label=m)
ax.axvline(20, color=INK, ls=":", lw=1.2)
ax.set_xlabel("PCA components kept (of 64 pixels)", color=MUTED); ax.legend(loc="lower right", title="validation accuracy, %", title_fontproperties=dict(size=8.5), **LEG)
ax.get_legend().get_title().set_color(MUTED); ax.set_xticks(KS)

# 3. the misread digits of split 0
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · What the SVM misreads", B); ax.set_xticks([]); ax.set_yticks([])
model, te = R["first"]["RBF SVM"]; p = model.predict(X[te]); wrong = te[p != y[te]]; pw = p[p != y[te]]
print("misread", [(int(y[i]), int(q)) for i, q in zip(wrong, pw)])
for j, (i, q) in enumerate(zip(wrong[:3], pw)):
    ia = ax.inset_axes([0.08, 0.66 - 0.29 * j, 0.40, 0.25]); ia.imshow(X[i].reshape(8, 8), cmap="gray"); ia.axis("off")
    ax.text(0.56, 0.805 - 0.29 * j, f"written: {y[i]}", color=INK, fontsize=12, transform=ax.transAxes)
    ax.text(0.56, 0.745 - 0.29 * j, f"read as: {q}", color=A, fontsize=12, transform=ax.transAxes)
ax.text(0.5, 0.025, f"RBF SVM, first split: {len(wrong)} wrong of {len(te)}", color=MUTED, fontsize=9, ha="center", transform=ax.transAxes)

# 4. shuffled folds vs neighbours together
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · The split matters", A)
names = list(R["folds"]); w = 0.38
for k, (o, col, lab) in enumerate((("shuffled", D, "rows shuffled"), ("neighbours kept together", A, "neighbouring rows kept together"))):
    v = [100 * np.mean(R["folds"][m][o]) for m in names]; b = ax.bar(np.arange(3) + (k - 0.5) * w, v, w * 0.94, color=col, label=lab)
    for r, q in zip(b, v): ax.text(r.get_x() + r.get_width() / 2, q + 0.12, f"{q:.1f}", color=INK, fontsize=9.5, ha="center")
ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_ylim(90, 102); ax.set_yticks([90, 92, 94, 96, 98, 100])
ax.legend(loc="upper left", **LEG); ax.set_xlabel("5-fold accuracy, % (axis starts at 90)", color=MUTED)

fig.text(0.035, 0.035, "Settings chosen on validation rows only, then one score on the test rows  ·  github.com/Priyankagautam08/ml-from-scratch", color=MUTED, fontsize=10.5)
out = os.path.join(HERE, "day21_digits.png"); fig.savefig(out, dpi=150, facecolor=BG)
d = os.path.join(HERE, "..", "notes", "figures", "digits"); os.makedirs(d, exist_ok=True)
fig.savefig(os.path.join(d, "01_overview.png"), dpi=150, facecolor=BG)
print("by k", {m: np.mean(v, axis=0).round(4).tolist() for m, v in R["by_k"].items()})
