"""Day 10 post image: decision trees I (impurity, choosing a split, the sorted sweep, greedy limits).

    python posts/make_day10_image.py
Also writes the same figure to notes/figures/decision_tree/01_overview.png.
"""
import os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


# ---------- the guide's code ----------
def gini(counts):
    p = counts / counts.sum(-1, keepdims=True)
    return 1 - (p ** 2).sum(-1)


def entropy(counts):
    p = counts / counts.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(p), 0).sum(-1)


def best_split_feature(x, Y, imp):
    order = np.argsort(x, kind="stable"); xs, Ys = x[order], Y[order]
    left = np.cumsum(Ys, 0)[:-1]; total = Ys.sum(0); right = total - left
    n = len(x); nl = np.arange(1, n)
    gain = imp(total[None])[0] - (nl * imp(left) + (n - nl) * imp(right)) / n
    gain[xs[1:] == xs[:-1]] = -np.inf
    i = int(np.argmax(gain))
    return gain[i], (xs[i] + xs[i + 1]) / 2


def best_split(X, Y, imp):
    best = (-np.inf, None, None)
    for j in range(X.shape[1]):
        g, t = best_split_feature(X[:, j], Y, imp)
        if g > best[0] + 1e-12:
            best = (g, j, t)
    return best


def best_split_naive(X, Y, imp):
    best = (-np.inf, None, None); n = len(X); parent = imp(Y.sum(0)[None])[0]
    for j in range(X.shape[1]):
        v = np.unique(X[:, j])
        for t in (v[1:] + v[:-1]) / 2:
            m = X[:, j] <= t
            g = parent - (m.sum() * imp(Y[m].sum(0)[None])[0] + (~m).sum() * imp(Y[~m].sum(0)[None])[0]) / n
            if g > best[0] + 1e-12:
                best = (g, j, t)
    return best


def grow(X, Y, depth, max_depth, imp=gini):
    counts = Y.sum(0)
    if depth == max_depth or (counts > 0).sum() == 1:
        return counts
    g, j, t = best_split(X, Y, imp)
    if j is None or g <= 0:
        return counts
    m = X[:, j] <= t
    return (j, t, grow(X[m], Y[m], depth + 1, max_depth, imp), grow(X[~m], Y[~m], depth + 1, max_depth, imp))


def predict(node, X):
    out = []
    for x in X:
        nd = node
        while isinstance(nd, tuple):
            j, t, l, r = nd; nd = l if x[j] <= t else r
        out.append(nd.argmax())
    return np.array(out)


fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 10 / 30  ·  Decision trees I: the best split", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Try every feature and every threshold. Keep the split that lowers impurity the most. Then do it again in each half.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. impurity curves
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Three ways to score a node", D)
p = np.linspace(0, 1, 401); P = np.c_[p, 1 - p]
ax.plot(p, gini(P), color=B, lw=2.6, label="Gini  1 − Σ p²")
ax.plot(p, entropy(P) / 2, color=C, lw=2.6, label="entropy ÷ 2")
ax.plot(p, 1 - np.maximum(p, 1 - p), color=A, lw=2.2, ls="--", label="error  1 − max p")
ax.set_xlabel("share of class 1 in the node", color=MUTED); ax.set_ylim(0, 0.62)
ax.legend(loc="upper right", **LEG)
ax.text(0.5, 0.03, "Gini and entropy are curved;\nerror is a straight tent", color=INK, fontsize=9, ha="center")

# 2. same error, different Gini
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Why not just count errors?", C)
splits = {"A: (300,100) | (100,300)": [(300, 100), (100, 300)], "B: (200,400) | (200,0)": [(200, 400), (200, 0)]}
sc = {}
for nm, kids in splits.items():
    K = np.array(kids, float); w = K.sum(1) / K.sum()
    sc[nm] = [(w * (1 - K.max(1) / K.sum(1))).sum(), (w * gini(K)).sum(), (w * entropy(K)).sum() / 2]
print("split scores (error, gini, entropy/2)", {k[0]: np.round(v, 4) for k, v in sc.items()})
x = np.arange(3)
for i, (nm, v) in enumerate(sc.items()):
    bars = ax.bar(x + (i - 0.5) * 0.38, v, 0.36, color=[D, MUTED][i], label=nm)
    for xx, vv in zip(x + (i - 0.5) * 0.38, v):
        ax.text(xx, vv + 0.01, f"{vv:.3f}", color=INK, fontsize=8.5, ha="center")
ax.set_xticks(x); ax.set_xticklabels(["error", "Gini", "entropy ÷ 2"]); ax.set_ylim(0, 0.62)
ax.set_ylabel("impurity after the split (lower is better)", color=MUTED, labelpad=2)
ax.legend(loc="upper left", title="children (class 0, class 1)", title_fontsize=8.5, **LEG).get_title().set_color(MUTED)
ax.text(1, 0.455, "error: a tie.\nGini and entropy prefer B,\nwhich makes one pure child", color=INK, fontsize=9, ha="center")

# 3. sorted sweep vs naive search
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Sort once, sweep once", B)
rng = np.random.default_rng(0); ns = [250, 500, 1000, 2000, 4000]; t1, t2 = [], []
for n in ns:
    X = rng.normal(size=(n, 5)); Y = np.eye(2)[(X[:, 0] + rng.normal(0, 1, n) > 0).astype(int)]
    a = [];
    for _ in range(5):
        t = time.perf_counter(); r1 = best_split(X, Y, gini); a.append(time.perf_counter() - t)
    t1.append(min(a))
    t = time.perf_counter(); r2 = best_split_naive(X, Y, gini); t2.append(time.perf_counter() - t)
    assert r1[1] == r2[1] and np.isclose(r1[2], r2[2])
print("sweep ms", np.round(np.array(t1) * 1e3, 2), "naive ms", np.round(np.array(t2) * 1e3, 1), "ratio", np.round(np.array(t2) / t1))
ax.loglog(ns, np.array(t2) * 1e3, "o-", color=A, lw=2.4, label="recount every threshold  O(n²)")
ax.loglog(ns, np.array(t1) * 1e3, "o-", color=B, lw=2.4, label="sort + running counts  O(n log n)")
ax.text(ns[-1], t2[-1] * 1e3 * 2.2, f"{t2[-1] / t1[-1]:.0f}× slower at n = {ns[-1]:,}", color=A, fontsize=9, ha="right")
ax.set_xlabel("rows in the node (5 features)", color=MUTED); ax.set_ylabel("time to find the best split (ms)", color=MUTED, labelpad=2)
ax.legend(loc="upper left", **LEG); ax.set_ylim(0.05, 1e5)
ax.set_xticks(ns); ax.set_xticklabels([f"{n:,}" for n in ns]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.text(0.97, 0.04, "same split both ways", color=MUTED, fontsize=8.5, ha="right", transform=ax.transAxes)

# 4. greedy is short-sighted: XOR
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Greedy can't see ahead", A)
X = rng.uniform(-1, 1, (1000, 2)); y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
Xt = rng.uniform(-1, 1, (5000, 2)); yt = ((Xt[:, 0] > 0) ^ (Xt[:, 1] > 0)).astype(int)
Y = np.eye(2)[y]
root = best_split(X, Y, gini); m0 = X[:, 0] <= 0
g0 = gini(Y.sum(0)[None])[0] - (m0.sum() * gini(Y[m0].sum(0)[None])[0] + (~m0).sum() * gini(Y[~m0].sum(0)[None])[0]) / len(X)
print("xor greedy root", root, "gain of x1 <= 0:", g0)
depths = range(1, 7); acc = [(predict(grow(X, Y, 0, d), Xt) == yt).mean() for d in depths]
print("xor greedy acc by depth", np.round(acc, 4))
ax.plot(list(depths), acc, "o-", color=A, lw=2.4, label="greedy tree")
ax.plot([2], [1.0], "*", color=B, ms=16, label="best depth-2 tree: x₁ ≤ 0, then x₂ ≤ 0")
ax.set_ylim(0.4, 1.25); ax.set_yticks([.4, .5, .6, .7, .8, .9, 1]); ax.set_xticks(list(depths)); ax.set_xlabel("max depth", color=MUTED); ax.set_ylabel("test accuracy", color=MUTED, labelpad=2)
ax.legend(loc="upper left", **LEG)
ins = ax.inset_axes([0.6, 0.07, 0.36, 0.3]); ins.set_facecolor("#0F172A")
ins.scatter(X[:, 0], X[:, 1], s=1.5, c=np.where(y, B, A), lw=0); ins.set_xticks([]); ins.set_yticks([])
[s.set_color("#334155") for s in ins.spines.values()]
ax.text(3.2, 0.92, f"the perfect first cut\ngains only {g0:.5f}:\nalone it looks useless", color=INK, fontsize=8.5, va="top")

fig.text(0.035, 0.035, "gain = impurity(parent) − Σ (nₖ / n) · impurity(childₖ)        "
         "Every curve and number on this image is computed by the script  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day10_decision_tree.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "decision_tree"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
