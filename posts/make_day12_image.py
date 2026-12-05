"""Day 12 post image: random forests (more trees, decorrelation, out-of-bag error, importance bias).

    python posts/make_day12_image.py
Also writes the same figure to notes/figures/random_forest/01_overview.png.
Uses scikit-learn's forest for speed; the guide checks the from-scratch forest against it.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as DT

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


X, y = make_classification(2000, 20, n_informative=6, n_redundant=6, flip_y=0.05, class_sep=0.8, random_state=0)
tr, te, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 12 / 30  ·  Random forests", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Grow many deep trees, each on a bootstrap sample and a random few features per split. Average their votes.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. accuracy vs number of trees
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · More trees, then a plateau", D)
ns = [1, 5, 10, 25, 50, 100, 200, 400]; single = DT(random_state=0).fit(tr, ytr).score(te, yte)
bag = [RF(n, max_features=None, random_state=0).fit(tr, ytr).score(te, yte) for n in ns]
rf = [RF(n, max_features="sqrt", random_state=0).fit(tr, ytr).score(te, yte) for n in ns]
print("single", single, "bagging", np.round(bag, 4), "rf", np.round(rf, 4))
ax.axhline(single, color=MUTED, ls="--", lw=1.4, label=f"one full tree ({single:.1%})")
ax.plot(ns, bag, "o-", color=C, lw=2.2, ms=4, label="bagging (all 20 features)")
ax.plot(ns, rf, "o-", color=B, lw=2.6, ms=4, label="random forest (√20 ≈ 4 per split)")
ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.minorticks_off(); ax.set_ylim(0.76, 0.93)
ax.set_xlabel("number of trees", color=MUTED)
ax.legend(loc="lower right", **LEG); ax.text(0.04, 0.955, "test accuracy", color=MUTED, fontsize=9, transform=ax.transAxes, va="top")

# 2. decorrelation: features per split
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Weaker trees, better forest", C)
ms = [1, 2, 4, 8, 12, 20]; rho, acc, one = [], [], []
for m in ms:
    f = RF(200, max_features=m, random_state=0).fit(tr, ytr)
    P = np.array([t.predict_proba(te)[:, 1] for t in f.estimators_])
    rho.append(np.corrcoef(P)[np.triu_indices(len(P), 1)].mean()); acc.append(f.score(te, yte))
    one.append(np.mean([(t.predict(te) == yte).mean() for t in f.estimators_]))
print("m", ms, "rho", np.round(rho, 3), "forest", np.round(acc, 4), "one tree", np.round(one, 4))
ax.plot(ms, acc, "o-", color=B, lw=2.6, ms=4, label="forest accuracy")
ax.plot(ms, one, "o-", color=MUTED, lw=2.2, ms=4, label="average single-tree accuracy")
ax.plot(ms, rho, "o--", color=A, lw=2.2, ms=4, label="correlation between trees")
ax.set_xticks(ms); ax.set_ylim(0, 1.08); ax.set_xlabel("features tried at each split (max_features)", color=MUTED)
ax.legend(loc="lower right", **LEG)
ax.text(0.04, 0.955, "best forest at 4–8: trees still decent,\nbut far less alike", color=INK, fontsize=8.8, transform=ax.transAxes, va="top")

# 3. out-of-bag vs test accuracy
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · A free test set: out-of-bag", B)
oo, tt = [], []
for s in range(20):
    a, b, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=s)
    f = RF(300, oob_score=True, random_state=s).fit(a, ya); oo.append(f.oob_score_); tt.append(f.score(b, yb))
oo, tt = np.array(oo), np.array(tt)
print("oob", oo.mean().round(4), "test", tt.mean().round(4), "mean |diff|", np.abs(oo - tt).mean().round(4))
ax.scatter(tt, oo, s=40, color=B, edgecolor=INK, lw=0.5, zorder=3)
lo, hi = 0.86, 0.93; ax.plot([lo, hi], [lo, hi], ls="--", color=MUTED, lw=1)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xlabel("accuracy on the held-out 30%", color=MUTED); ax.set_ylabel("out-of-bag accuracy (training rows only)", color=MUTED, labelpad=2)
ax.text(0.04, 0.955, f"20 random splits, 300 trees\nmean OOB {oo.mean():.1%}, mean test {tt.mean():.1%}\nmean gap {np.abs(oo - tt).mean() * 100:.1f} points",
        color=INK, fontsize=8.8, transform=ax.transAxes, va="top")
ax.text(0.96, 0.04, "each row is scored only by\nthe ~37% of trees that never saw it", color=MUTED, fontsize=8.5, transform=ax.transAxes, ha="right")

# 4. importance bias
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Importance can lie", A)
res = []
for s in range(10):
    r = np.random.default_rng(s); n = 1000
    f2, f3 = r.integers(0, 2, n), r.integers(0, 3, n)                         # informative, 2 and 3 values
    nn, nc = r.normal(size=n), r.integers(0, 3, n)                             # pure noise
    yy = (r.random(n) < 1 / (1 + np.exp(-(1.5 * (f2 - 0.5) + 0.8 * (f3 - 1))))).astype(int)
    XX = np.c_[f2, f3, nn, nc]
    a, b, ya, yb = train_test_split(XX, yy, test_size=0.3, stratify=yy, random_state=s)
    f = RF(300, random_state=s).fit(a, ya)
    pi = permutation_importance(f, b, yb, n_repeats=20, random_state=0).importances_mean
    res.append(np.r_[f.feature_importances_, pi])
R = np.mean(res, 0); mdi, raw = R[:4], R[4:]; perm = raw / raw[raw > 0].sum()   # share of the positive total
print("MDI", mdi.round(3), "permutation accuracy drop", raw.round(4), "as share", perm.round(3))
names = ["signal,\n2 values", "signal,\n3 values", "noise,\ncontinuous", "noise,\n3 values"]; x = np.arange(4)
ax.bar(x - 0.2, mdi, 0.4, color=A, label="impurity importance (MDI)"); ax.bar(x + 0.2, perm, 0.4, color=B, label="permutation importance (test set)")
for i in range(4):
    ax.text(x[i] - 0.2, mdi[i] + 0.015, f"{mdi[i]:.2f}", color=A, fontsize=8.5, ha="center")
    ax.text(x[i] + 0.2, max(perm[i], 0) + 0.015, f"{perm[i]:.2f}", color=B, fontsize=8.5, ha="center")
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(-0.05, 1.0)
ax.set_ylabel("share of total importance (mean of 10 runs)", color=MUTED, labelpad=2); ax.legend(loc="upper left", **LEG)

fig.text(0.035, 0.035, "variance of an average of B trees = ρσ² + (1 − ρ)σ²/B        "
         "Data: 2,000 points, 20 features, 70/30 split (panel 4: its own data)  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day12_random_forest.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "random_forest"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
