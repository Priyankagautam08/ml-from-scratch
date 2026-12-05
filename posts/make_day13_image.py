"""Day 13 post image: gradient boosting (fitting residuals, learning rate, tree depth, boosting vs forest).

    python posts/make_day13_image.py
Also writes the same figure to notes/figures/gradient_boosting/01_overview.png.
Panel 1 uses the guide's from-scratch code; panels 2-4 use scikit-learn for speed
(the guide shows the two give identical training predictions).
"""
import os, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import (GradientBoostingClassifier as GBC, GradientBoostingRegressor as GBR,
                              RandomForestClassifier as RFC, RandomForestRegressor as RFR)
from sklearn.metrics import log_loss, mean_squared_error as mse
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


# ---------- the guide's regression boosting, small version for panel 1 ----------
def best_split(X, r):
    n = len(r); best = (0.0, None, None); nl = np.arange(1, n); total = r.sum()
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable"); xs, rs = X[order, j], r[order]
        sl = np.cumsum(rs)[:-1]; sr = total - sl
        gain = sl ** 2 / nl + sr ** 2 / (n - nl) - total ** 2 / n
        gain[xs[1:] == xs[:-1]] = -np.inf
        i = int(np.argmax(gain))
        if gain[i] > best[0] + 1e-12:
            best = (gain[i], j, (xs[i] + xs[i + 1]) / 2)
    return best


def fit_tree(X, r, depth):
    if depth == 0 or len(r) < 2:
        return r.mean()
    g, j, t = best_split(X, r)
    if j is None:
        return r.mean()
    m = X[:, j] <= t
    return (j, t, fit_tree(X[m], r[m], depth - 1), fit_tree(X[~m], r[~m], depth - 1))


def tree_predict(nd, X):
    if not isinstance(nd, tuple):
        return np.full(len(X), nd)
    j, t, l, r = nd; m = X[:, j] <= t; out = np.empty(len(X))
    out[m] = tree_predict(l, X[m]); out[~m] = tree_predict(r, X[~m]); return out


fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 13 / 30  ·  Gradient boosting", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Start with a constant. Fit a small tree to what is still wrong. Add a fraction of it. Repeat a few hundred times.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. fitting residuals in 1-D
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Each tree fixes the residuals", D)
rng = np.random.default_rng(0); x = np.sort(rng.uniform(0, 10, 200)); yy = np.sin(x) + 0.3 * x + rng.normal(0, 0.3, 200)
X1 = x[:, None]; grid = np.linspace(0, 10, 500)[:, None]; F = np.full(200, yy.mean()); G = np.full(500, yy.mean()); lr = 0.3
ax.scatter(x, yy, s=6, color=MUTED, alpha=0.6, lw=0)
show = {1: A, 5: C, 50: B}
for k in range(1, 51):
    tr = fit_tree(X1, yy - F, 2); F += lr * tree_predict(tr, X1); G += lr * tree_predict(tr, grid)
    if k in show:
        ax.plot(grid[:, 0], G, color=show[k], lw=2.4, label=f"after {k} tree{'s' if k > 1 else ''}  (train MSE {np.mean((yy - F) ** 2):.2f})")
ax.axhline(yy.mean(), color=MUTED, ls=":", lw=1, label="start: the mean")
ax.set_xlabel("x", color=MUTED); ax.legend(loc="upper left", **LEG); ax.set_ylim(-1.5, 6.2)
ax.text(0.97, 0.04, "depth-2 trees, learning rate 0.3\nnoise variance 0.09", color=MUTED, fontsize=8.5, ha="right", transform=ax.transAxes)

# data for panels 2-4
X, y = make_friedman1(2000, noise=1.0, random_state=0)
a, b, ya, yb = train_test_split(X, y, test_size=0.5, random_state=0)

# 2. learning rate vs number of trees
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Small steps, more trees", C)
for lr_, col in [(1.0, A), (0.3, C), (0.1, B), (0.03, D)]:
    g = GBR(n_estimators=2000, learning_rate=lr_, max_depth=3, random_state=0).fit(a, ya)
    e = np.array([mse(yb, p) for p in g.staged_predict(b)])
    ax.plot(np.arange(1, 2001), e, color=col, lw=2.2, label=f"learning rate {lr_}  (best {e.min():.2f})")
    ax.plot(e.argmin() + 1, e.min(), "o", color=col, ms=6)
    print("lr", lr_, "best", e.min().round(3), "at", e.argmin() + 1, "end", e[-1].round(3))
ax.axhline(1.0, color=INK, ls=":", lw=1); ax.text(1.2, 1.08, "noise variance = 1", color=INK, fontsize=8.5)
ax.set_xscale("log"); ax.set_ylim(0, 12); ax.set_xlabel("number of trees", color=MUTED); ax.set_ylabel("test MSE", color=MUTED, labelpad=2)
ax.legend(loc="upper right", **LEG)

# 3. tree depth
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Depth = interaction order", B)
depths = [1, 2, 3, 4, 6, 8]; best = []
for d in depths:
    g = GBR(n_estimators=2000, learning_rate=0.1, max_depth=d, random_state=0).fit(a, ya)
    best.append(min(mse(yb, p) for p in g.staged_predict(b)))
print("depth", depths, "best mse", np.round(best, 3))
ax.bar(range(len(depths)), best, color=[A if d == 1 else B if d == 2 else MUTED for d in depths], width=0.65)
for i, v in enumerate(best):
    ax.text(i, v + 0.06, f"{v:.2f}", color=INK, fontsize=9, ha="center")
ax.set_xticks(range(len(depths))); ax.set_xticklabels(depths); ax.set_xlabel("max depth of each tree", color=MUTED)
ax.set_ylabel("best test MSE over 2,000 trees", color=MUTED, labelpad=2); ax.set_ylim(0, 4.6)
ax.text(0.03, 0.955, "y = 10 sin(πx₁x₂) + 20(x₃ − ½)² + 10x₄ + 5x₅\nstumps cannot model x₁·x₂", color=INK, fontsize=8.5, transform=ax.transAxes, va="top")

# 4. boosting vs forest, number of trees chosen on a validation split
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Boosting vs forest", A)
a2, v2, ya2, yv2 = train_test_split(a, ya, test_size=0.25, random_state=0)
g = GBR(n_estimators=2000, learning_rate=0.1, max_depth=3, random_state=0).fit(a2, ya2)
n_best = int(np.argmin([mse(yv2, p) for p in g.staged_predict(v2)])) + 1
gb_mse = mse(yb, GBR(n_estimators=n_best, learning_rate=0.1, max_depth=3, random_state=0).fit(a, ya).predict(b))
rf_mse = mse(yb, RFR(500, random_state=0, n_jobs=-1).fit(a, ya).predict(b))
Xc, yc = make_classification(2000, 20, n_informative=6, n_redundant=6, flip_y=0.05, class_sep=0.8, random_state=0)
ca, cb, cya, cyb = train_test_split(Xc, yc, test_size=0.3, stratify=yc, random_state=0)
ca2, cv2, cya2, cyv2 = train_test_split(ca, cya, test_size=0.25, stratify=cya, random_state=0)
gc = GBC(n_estimators=1000, learning_rate=0.1, max_depth=3, random_state=0).fit(ca2, cya2)
nc = int(np.argmin([log_loss(cyv2, p) for p in gc.staged_predict_proba(cv2)])) + 1
gb_acc = GBC(n_estimators=nc, learning_rate=0.1, max_depth=3, random_state=0).fit(ca, cya).score(cb, cyb)
rf_acc = RFC(200, random_state=0).fit(ca, cya).score(cb, cyb)
print("regression: trees", n_best, "GB mse", round(gb_mse, 3), "RF mse", round(rf_mse, 3), "| classification: trees", nc, "GB acc", gb_acc, "RF acc", rf_acc)
ax.set_xticks([]); ax.set_yticks([])
for (lo, hi), vals, fmt, ylab, lim, ttl in [((0.56, 0.34), [gb_mse, rf_mse], "{:.2f}", "test MSE ↓", (0, 4.8), "Friedman #1 (regression)"),
                                            ((0.09, 0.34), [gb_acc, rf_acc], "{:.1%}", "test accuracy ↑", (0.8, 0.92), "Day 12 data (classification)")]:
    ia = ax.inset_axes([0.2, lo, 0.75, hi]); ia.set_facecolor("#1E293B"); [q.set_color("#334155") for q in ia.spines.values()]
    ia.bar([0, 1], vals, color=[B, MUTED], width=0.55); ia.set_xticks([0, 1]); ia.set_xticklabels(["boosting", "forest"], fontsize=9)
    ia.tick_params(colors=MUTED, labelsize=8.5); ia.set_ylim(*lim); ia.set_ylabel(ylab, color=MUTED, fontsize=9)
    ia.set_title(ttl, color=INK, fontsize=9.5, pad=4)
    for k, v in enumerate(vals):
        ia.text(k, v + (lim[1] - lim[0]) * 0.03, fmt.format(v), color=INK, ha="center", fontsize=9.5)
ax.text(0.5, 0.012, "boosting: tree count chosen on validation data", color=MUTED, fontsize=8, ha="center", transform=ax.transAxes)

fig.text(0.035, 0.035, "F_m(x) = F_{m−1}(x) + η · h_m(x),  h_m fitted to −∂L/∂F        "
         "Friedman #1: 2,000 points, noise sd 1, 50/50 split  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day13_gradient_boosting.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "gradient_boosting"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
