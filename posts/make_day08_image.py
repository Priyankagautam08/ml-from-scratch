"""Day 8 post image: K-means, Lloyd's algorithm and k-means++ seeding.

    python posts/make_day08_image.py
Also writes the same figure to notes/figures/kmeans/01_overview.png.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from sklearn.datasets import make_blobs

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


# ---------- k-means from scratch (same code as the guide) ----------
def sq_dists(X, C):
    return np.maximum((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :], 0)


def init_random(X, k, rng):
    return X[rng.choice(len(X), k, replace=False)]


def init_pp(X, k, rng):
    C = [X[rng.integers(len(X))]]
    d2 = sq_dists(X, np.array(C))[:, 0]
    for _ in range(1, k):
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        d2 = np.minimum(d2, sq_dists(X, C[-1][None])[:, 0])
    return np.array(C)


def init_pp_greedy(X, k, rng, trials=None):
    trials = trials or 2 + int(np.log(k))
    C = [X[rng.integers(len(X))]]
    d2 = sq_dists(X, np.array(C))[:, 0]
    for _ in range(1, k):
        cand = rng.choice(len(X), trials, p=d2 / d2.sum())
        new_d2 = np.minimum(d2[None, :], sq_dists(X[cand], X))
        best = new_d2.sum(1).argmin()
        C.append(X[cand[best]]); d2 = new_d2[best]
    return np.array(C)


def lloyd(X, C, n_iters=300, tol=1e-6):
    C = C.copy(); path, inertia = [C.copy()], []
    for _ in range(n_iters):
        D = sq_dists(X, C); labels = D.argmin(1)
        inertia.append(D[np.arange(len(X)), labels].sum())
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(len(C))])
        shift = ((new - C) ** 2).sum(); C = new; path.append(C.copy())
        if shift <= tol:
            break
    D = sq_dists(X, C); labels = D.argmin(1)
    return C, labels, D[np.arange(len(X)), labels].sum(), np.array(path), inertia


# 25 well-separated clusters on a 5 x 5 grid
G = np.array([(i, j) for i in range(5) for j in range(5)], float) * 10
X, y = make_blobs(1000, centers=G, cluster_std=1.0, random_state=0)
K, RUNS = 25, 500
INITS = {"random points": (init_random, A), "k-means++": (init_pp, C), "greedy k-means++": (init_pp_greedy, B)}


def missed(C):
    return K - len(set(sq_dists(C, G).argmin(1)))


stats = {}
for name, (f, _) in INITS.items():
    rng = np.random.default_rng(0); m0, m1, it, curves = [], [], [], []
    for s in range(RUNS):
        C0 = f(X, K, rng); Cf, lab, inert, path, hist = lloyd(X, C0)
        m0.append(missed(C0)); m1.append(missed(Cf)); it.append(len(hist))
        if s < 30: curves.append(hist + [inert])
    stats[name] = dict(start=np.mean(m0), end=np.mean(m1), found=np.mean(np.array(m1) == 0), iters=np.mean(it), curves=curves)
    print(f"{name:18s} missed at start {np.mean(m0):.2f}  after Lloyd {np.mean(m1):.3f}  all 25 found {np.mean(np.array(m1) == 0):.3f}  iterations {np.mean(it):.1f}")

fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 8 / 30  ·  K-means and k-means++", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Assign each point to its nearest centre, move each centre to its points' mean, repeat. Where you start decides where you end.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. one Lloyd run from random points: centres move, but cannot leave a crowded cluster
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Lloyd from a random start", A)
rng = np.random.default_rng(4); C0 = init_random(X, K, rng); Cf, lab, inert, path, hist = lloyd(X, C0)
ax.scatter(X[:, 0], X[:, 1], s=4, color=MUTED, alpha=0.45, lw=0)
for j in range(K):
    ax.plot(path[:, j, 0], path[:, j, 1], color=C, lw=1.2, alpha=0.9)
ax.scatter(C0[:, 0], C0[:, 1], s=22, facecolor="none", edgecolor=C, lw=1.2, label="start")
ax.scatter(Cf[:, 0], Cf[:, 1], s=40, color=C, marker="X", lw=0, label="end")
own = sq_dists(Cf, G).argmin(1); empty = [g for g in range(K) if g not in own]
for g in empty:
    ax.scatter(*G[g], s=900, facecolor="none", edgecolor=A, lw=2)
print("panel 1: clusters with no centre", len(empty))
ax.set_xlim(-6, 48); ax.set_ylim(-14, 60); ax.set_xticks([]); ax.set_yticks([])
ax.text(-4, 58, f"{len(empty)} clusters end with no centre (red);\nothers end with two", color=A, fontsize=8.5, va="top")
ax.legend(loc="lower center", ncol=2, **LEG, markerscale=1.2)

# 2. inertia never goes up
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Inertia never goes up", D)
best = min(min(c[-1] for c in s["curves"]) for s in stats.values())
for name, (f, col) in INITS.items():
    for i, c in enumerate(stats[name]["curves"]):
        ax.plot(range(len(c)), c, color=col, lw=1.1, alpha=0.35, label=name if i == 0 else None)
ax.axhline(best, color=INK, ls="--", lw=1); ax.text(24, best * 1.08, "best found", color=INK, fontsize=8.5, ha="right")
ax.set_yscale("log"); ax.set_xlim(0, 25); ax.set_xlabel("Lloyd iteration (30 runs per method)", color=MUTED)
ax.set_yticks([2000, 5000, 10000, 20000, 50000]); ax.set_yticklabels(["2k", "5k", "10k", "20k", "50k"]); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_ylabel("inertia (log scale)", color=MUTED, labelpad=2)
leg = ax.legend(loc="upper right", **LEG)
for h in leg.legend_handles: h.set_alpha(1); h.set_linewidth(2.4)

# 3. clusters missed, at the start and after Lloyd
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · The start decides", C)
names = list(INITS); x = np.arange(3)
s0 = [stats[n]["start"] for n in names]; s1 = [stats[n]["end"] for n in names]
ax.bar(x - 0.2, s0, 0.4, color=MUTED, label="at the start"); ax.bar(x + 0.2, s1, 0.4, color=[INITS[n][1] for n in names], label="after Lloyd")
for i, n in enumerate(names):
    ax.text(x[i] - 0.2, s0[i] + 0.15, f"{s0[i]:.1f}", color=INK, fontsize=9, ha="center")
    ax.text(x[i] + 0.2, s1[i] + 0.15, f"{s1[i]:.2f}" if s1[i] < 0.1 else f"{s1[i]:.1f}", color=INK, fontsize=9, ha="center")
    ax.text(x[i], 10.6, f"all 25\nfound\n{stats[n]['found']:.0%}", color=INITS[n][1], fontsize=9.5, ha="center", weight="bold")
ax.set_xticks(x); ax.set_xticklabels(["random\npoints", "k-means++", "greedy\nk-means++"], fontsize=9)
ax.set_ylim(0, 12.6); ax.set_ylabel("true clusters with no centre (mean of 500 runs)", color=MUTED, labelpad=2, fontsize=9)
ax.legend(loc="center right", **LEG)

# 4. restarts: chance that the best of n runs finds all 25
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Seeding beats restarts", B)
n = np.arange(1, 21)
for name, (f, col) in INITS.items():
    p = stats[name]["found"]
    ax.plot(n, 1 - (1 - p) ** n, "o-", color=col, lw=2.2, ms=3.5, label=name)
    print(name, "P(all 25) with 10 restarts", round(1 - (1 - p) ** 10, 3))
ax.set_ylim(-0.03, 1.05); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("restarts (n_init)", color=MUTED)
ax.set_ylabel("chance that the best run finds all 25", color=MUTED, labelpad=2)
ax.legend(loc="center right", **LEG)
ax.text(0.5, 0.06, "1 − (1 − p)ⁿ, p from 500 single runs", color=MUTED, fontsize=8.5, transform=ax.transAxes, ha="center")

fig.text(0.035, 0.035, "inertia = Σᵢ ‖xᵢ − μ_c(i)‖²        "
         "1,000 points, 25 clusters on a 5 × 5 grid, k = 25, 500 runs per start method  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day08_kmeans.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "kmeans"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
