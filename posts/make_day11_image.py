"""Day 11 post image: decision trees II (depth vs overfitting, label noise, pruning, stopping rules).

    python posts/make_day11_image.py
Also writes the same figure to notes/figures/decision_tree_growth/01_overview.png.
Uses scikit-learn's tree for speed; the guide checks the from-scratch tree against it.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier as Tree

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)
SPLITS = 20


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


def data(flip, seed=0):
    return make_classification(1500, 10, n_informative=5, flip_y=flip, random_state=seed)


def splits(X, y):
    for s in range(SPLITS):
        yield train_test_split(X, y, test_size=0.3, stratify=y, random_state=s)


def cv_pruned(a, ya):
    alphas = Tree(random_state=0).cost_complexity_pruning_path(a, ya).ccp_alphas[:-1]
    return GridSearchCV(Tree(random_state=0), {"ccp_alpha": alphas}, cv=5).fit(a, ya).best_estimator_


X, y = data(0.1)
fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 11 / 30  ·  Decision trees II: when to stop", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "A tree grown to the end gets every training point right, noise included. Stopping rules and pruning trade that for test accuracy.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. depth vs train / test accuracy
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Deeper fits noise", D)
depths = np.arange(1, 16); tr = np.zeros(15); te = np.zeros(15)
for a, b, ya, yb in splits(X, y):
    for i, d in enumerate(depths):
        m = Tree(max_depth=d, random_state=0).fit(a, ya); tr[i] += m.score(a, ya) / SPLITS; te[i] += m.score(b, yb) / SPLITS
print("train", np.round(tr, 3)); print("test", np.round(te, 3))
ax.plot(depths, tr, "o-", color=MUTED, lw=2.2, ms=3.5, label="training accuracy")
ax.plot(depths, te, "o-", color=D, lw=2.6, ms=3.5, label="test accuracy")
bd = depths[te.argmax()]; ax.axvline(bd, color=INK, ls=":", lw=1)
ax.text(bd + 0.3, 0.71, f"best depth {bd}:\n{te.max():.1%} test", color=INK, fontsize=9)
ax.set_ylim(0.68, 1.02); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15]); ax.set_xlabel("max depth (mean of 20 splits)", color=MUTED)
ax.legend(loc="upper left", **LEG)

# 2. label noise: leaves of the full tree vs the pruned tree
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Noise grows the tree", C)
flips = [0.0, 0.1, 0.2, 0.3]; LF, LP, AF, AP = [], [], [], []
for f in flips:
    Xf, yf = data(f); lf, lp, af, ap = [], [], [], []
    for a, b, ya, yb in list(splits(Xf, yf))[:10]:
        full = Tree(random_state=0).fit(a, ya); pr = cv_pruned(a, ya)
        lf.append(full.get_n_leaves()); lp.append(pr.get_n_leaves()); af.append(full.score(b, yb)); ap.append(pr.score(b, yb))
    LF.append(np.mean(lf)); LP.append(np.mean(lp)); AF.append(np.mean(af)); AP.append(np.mean(ap))
print("noise", flips, "leaves full", np.round(LF, 1), "pruned", np.round(LP, 1), "acc full", np.round(AF, 3), "pruned", np.round(AP, 3))
x = np.arange(4)
ax.bar(x - 0.2, LF, 0.4, color=MUTED, label="fully grown"); ax.bar(x + 0.2, LP, 0.4, color=C, label="pruned (alpha by 5-fold CV)")
for i in range(4):
    ax.text(x[i] - 0.2, LF[i] + 4, f"{LF[i]:.0f}", color=INK, fontsize=8.5, ha="center")
    ax.text(x[i] + 0.2, LP[i] + 4, f"{LP[i]:.0f}", color=C, fontsize=8.5, ha="center")
ax.set_xticks(x); ax.set_xticklabels([f"{int(f * 100)}%" for f in flips]); ax.set_xlabel("labels assigned at random (flip_y)", color=MUTED)
ax.set_ylabel("leaves (mean of 10 splits)", color=MUTED, labelpad=2); ax.set_ylim(0, max(LF) * 1.32)
ax.legend(loc="upper left", **LEG)

# 3. pruning path for one split
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Cost-complexity pruning", B)
a, b, ya, yb = next(splits(X, y))
alphas = Tree(random_state=0).cost_complexity_pruning_path(a, ya).ccp_alphas[:-1]
ms = [Tree(random_state=0, ccp_alpha=al).fit(a, ya) for al in alphas]
L = np.array([m.get_n_leaves() for m in ms]); TR = np.array([m.score(a, ya) for m in ms]); TE = np.array([m.score(b, yb) for m in ms])
best = cv_pruned(a, ya)
print("path: leaves", L[[0, -1]], "cv choice leaves", best.get_n_leaves(), "alpha", round(best.ccp_alpha, 5), "test full", TE[0].round(3), "cv-pruned", round(best.score(b, yb), 3))
ax.plot(L, TR, "o-", color=MUTED, lw=2, ms=3, label="training accuracy")
ax.plot(L, TE, "o-", color=B, lw=2.4, ms=3, label="test accuracy")
ax.axvline(best.get_n_leaves(), color=C, ls="--", lw=1.4)
ax.text(best.get_n_leaves() / 1.1, 0.695, f"CV picks\n{best.get_n_leaves()} leaves:\n{best.score(b, yb):.1%} test", color=C, fontsize=8.5, ha="right")
ax.text(L[0], 0.695, f"full tree,\n{L[0]} leaves:\n{TE[0]:.1%} test", color=INK, fontsize=8.5, ha="right")
ax.set_xscale("log"); ax.set_xlabel("leaves left after pruning (log scale)", color=MUTED); ax.set_ylim(0.68, 1.02)
ax.legend(loc="upper left", **LEG)

# 4. stopping rules compared
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Four ways to stop", A)
rules = {"full\ntree": None, "max\ndepth": {"max_depth": list(range(1, 16))},
         "min leaf\nsize": {"min_samples_leaf": [1, 2, 5, 10, 20, 40, 80]}, "pruning\n(α)": "ccp"}
acc = {k: [] for k in rules}; lv = {k: [] for k in rules}
for a, b, ya, yb in splits(X, y):
    for k, grid in rules.items():
        m = (Tree(random_state=0).fit(a, ya) if grid is None else cv_pruned(a, ya) if grid == "ccp"
             else GridSearchCV(Tree(random_state=0), grid, cv=5).fit(a, ya).best_estimator_)
        acc[k].append(m.score(b, yb)); lv[k].append(m.get_n_leaves())
names = list(rules); x = np.arange(4); mean = [np.mean(acc[k]) for k in names]; sd = [np.std(acc[k]) for k in names]
print({k.replace(chr(10), ' '): (round(np.mean(acc[k]), 4), round(np.std(acc[k]), 4), np.mean(lv[k])) for k in names})
ax.bar(x, mean, 0.6, yerr=sd, color=[MUTED, D, C, B], error_kw=dict(ecolor=INK, lw=1, capsize=3))
for i, k in enumerate(names):
    ax.text(x[i], mean[i] + sd[i] + 0.006, f"{mean[i]:.1%}\n{np.mean(lv[k]):.0f} leaves", color=INK, fontsize=8.5, ha="center")
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5); ax.set_ylim(0.70, 0.88)
ax.set_ylabel("test accuracy (mean ± sd, 20 splits)", color=MUTED, labelpad=2)
ax.text(0.5, 0.95, "each setting chosen by 5-fold CV", color=MUTED, fontsize=8.5, ha="center", transform=ax.transAxes)

fig.text(0.035, 0.035, "R_α(T) = R(T) + α·|leaves|        "
         "Data: 1,500 points, 10 features, 10% of labels random (except panel 2)  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day11_tree_growth.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "decision_tree_growth"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
