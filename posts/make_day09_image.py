"""Day 9 post image: choosing k (elbow, silhouette, gap statistic, stability).

    python posts/make_day09_image.py
Also writes the same figure to notes/figures/choosing_k/01_overview.png.
Uses scikit-learn's KMeans for speed; the guide checks the silhouette code against scikit-learn.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


def sq_dists(X, C):
    return np.maximum((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :], 0)


def silhouette(X, labels):
    """Mean silhouette: s = (b − a) / max(a, b) for every point."""
    D = np.sqrt(sq_dists(X, X)); ks = np.unique(labels); n = len(X)
    M = np.stack([D[:, labels == c].sum(1) for c in ks], 1)
    size = np.array([(labels == c).sum() for c in ks]); own = np.searchsorted(ks, labels)
    a = M[np.arange(n), own] / np.maximum(size[own] - 1, 1)
    M = M / size; M[np.arange(n), own] = np.inf; b = M.min(1)
    s = (b - a) / np.maximum(a, b); s[size[own] == 1] = 0
    return s.mean()


def fit(X, k, seed=0):
    return KMeans(k, n_init=10, random_state=seed).fit(X)


def stability(X, k, pairs=20, frac=0.8, seed=0):
    """Mean ARI between clusterings fitted on two random 80% subsamples, compared on all points."""
    rng = np.random.default_rng(seed); n = len(X); sc = []
    for p in range(pairs):
        i1, i2 = (rng.choice(n, int(frac * n), replace=False) for _ in range(2))
        sc.append(ari(KMeans(k, n_init=3, random_state=p).fit(X[i1]).predict(X),
                      KMeans(k, n_init=3, random_state=p + 1000).fit(X[i2]).predict(X)))
    return np.mean(sc)


def gap_pick(X, ks, B=10, seed=0):
    """Gap statistic (Tibshirani et al., 2001): smallest k with Gap(k) >= Gap(k+1) - s(k+1)."""
    rng = np.random.default_rng(seed); lo, hi = X.min(0), X.max(0); G, S = [], []
    for k in ks:
        w = np.log(KMeans(k, n_init=5, random_state=seed).fit(X).inertia_)
        wb = np.array([np.log(KMeans(k, n_init=5, random_state=seed).fit(rng.uniform(lo, hi, X.shape)).inertia_) for _ in range(B)])
        G.append(wb.mean() - w); S.append(wb.std() * np.sqrt(1 + 1 / B))
    return next((ks[i] for i in range(len(ks) - 1) if G[i] >= G[i + 1] - S[i + 1]), ks[-1])


ks = np.arange(1, 13)
blobs, yb = datasets.make_blobs(600, centers=4, cluster_std=1.0, random_state=0)
digits, yd = datasets.load_digits(return_X_y=True)
iris, yi = datasets.load_iris(return_X_y=True)
nested, yn = datasets.make_blobs(600, centers=np.array([[0, 0], [3, 0], [20, 0], [23, 0], [10, 17], [13, 17]], float),
                                 cluster_std=0.6, random_state=0)

fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 9 / 30  ·  Choosing k", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Inertia always falls as k grows, so it cannot choose k. Four rules that try, and where they disagree.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. elbow: clear on blobs, absent on digits
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · The elbow, when there is one", D)
for X, col, nm in [(blobs, D, "4 blobs"), (digits, A, "digits (10 classes)")]:
    I = np.array([fit(X, k).inertia_ for k in ks]); ax.plot(ks, I / I[0], "o-", color=col, lw=2.4, ms=4, label=nm)
    print(nm, "inertia share", np.round(I / I[0], 3))
ax.annotate("clear bend at 4", xy=(4, 0.17), xytext=(5.5, 0.38), color=D, fontsize=9, arrowprops=dict(arrowstyle="->", color=D))
ax.text(5.2, 0.80, "no bend at 10", color=A, fontsize=9)
ax.set_xticks([1, 2, 4, 6, 8, 10, 12]); ax.set_xlabel("k", color=MUTED); ax.set_ylabel("inertia ÷ inertia at k = 1", color=MUTED, labelpad=0)
ax.legend(loc="upper right", **LEG)

# 2. silhouette on iris picks 2, not 3
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Iris: 3 species, best k = 2", C)
k2 = ks[1:]
S = np.array([silhouette(iris, fit(iris, k).labels_) for k in k2]); R = np.array([ari(yi, fit(iris, k).labels_) for k in k2])
print("iris silhouette", np.round(S, 3), "ARI", np.round(R, 3))
ax.bar(k2, S, color=[C if k == k2[S.argmax()] else MUTED for k in k2], width=0.7, label="silhouette")
ax.plot(k2, R, "o-", color=B, lw=2.2, ms=4, label="agreement with species (ARI)")
ax.text(2, S[0] + 0.02, f"{S[0]:.2f}", color=C, ha="center", fontsize=9); ax.text(3, R[1] + 0.03, f"{R[1]:.2f}", color=B, ha="center", fontsize=9)
ax.set_xticks(k2); ax.set_ylim(0, 1); ax.set_xlabel("k", color=MUTED)
ax.text(4.3, 0.85, "two species overlap,\nso 2 groups are tighter", color=INK, fontsize=9)
ax.legend(loc="upper right", bbox_to_anchor=(1, 0.8), **LEG)

# 3. nested: 3 pairs of blobs, two right answers
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Three pairs: k = 3 or 6?", B)
St = np.array([stability(nested, k) for k in k2]); Sn = np.array([silhouette(nested, fit(nested, k).labels_) for k in k2])
print("nested stability", np.round(St, 3), "silhouette", np.round(Sn, 3))
ax.plot(k2, St, "o-", color=B, lw=2.4, ms=4, label="stability (ARI between subsamples)")
ax.plot(k2, Sn, "o-", color=C, lw=2.2, ms=4, label="silhouette")
for k in (3, 6):
    ax.axvline(k, color=INK, ls=":", lw=1)
ax.set_xticks(k2); ax.set_ylim(0, 1.75); ax.set_yticks([0, .2, .4, .6, .8, 1]); ax.set_xlabel("k", color=MUTED)
ax.legend(loc="upper left", **LEG)
ins = ax.inset_axes([0.5, 0.6, 0.47, 0.24]); ins.set_facecolor("#0F172A")
ins.scatter(nested[:, 0], nested[:, 1], s=2, c=fit(nested, 6).labels_, cmap="Set2", lw=0)
ins.set_xticks([]); ins.set_yticks([]); [s.set_color("#334155") for s in ins.spines.values()]
ax.text(3.15, 0.04, "pairs", color=INK, fontsize=8.5); ax.text(6.15, 0.04, "single blobs", color=INK, fontsize=8.5)

# 4. scoreboard
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · The rules disagree", A); ax.set_xticks([]); ax.set_yticks([])
wine = StandardScaler().fit_transform(datasets.load_wine().data)
K10 = list(range(1, 11)); rows = [("", "true", "silh.", "gap", "stab.")]
for nm, X, true in [("4 blobs", blobs, "4"), ("iris", iris, "3"), ("wine", wine, "3"), ("3 pairs", nested, "3 or 6")]:
    sil = K10[1:][int(np.argmax([silhouette(X, fit(X, k).labels_) for k in K10[1:]]))]
    g = sorted({gap_pick(X, K10, seed=s) for s in range(5)})
    stb = K10[1:][int(np.argmax([stability(X, k) for k in K10[1:]]))]
    rows.append((nm, true, str(sil), str(g[0]) if len(g) == 1 else f"{g[0]}–{g[-1]}", str(stb) + ("*" if nm == "3 pairs" else "")))
print(rows)
cx = [0.04, 0.36, 0.56, 0.72, 0.88]
for r, row in enumerate(rows):
    yy = 0.9 - r * 0.12
    for c, cell in enumerate(row):
        ok = r > 0 and c > 1 and cell.rstrip("*") in rows[r][1].split(" or ")
        col = INK if r == 0 or c < 2 else (B if ok else A)
        ax.text(cx[c], yy, cell, color=col, fontsize=10.5, weight="bold" if r == 0 else "normal", transform=ax.transAxes,
                ha="left" if c == 0 else "center")
ax.plot([0.03, 0.97], [0.86, 0.86], color="#334155", lw=1, transform=ax.transAxes)
ax.text(0.04, 0.29, "green = matches the known groups\nred = does not\n\ngap: range over 5 random seeds\n* k = 6 is almost tied (0.997 vs 1.000)\nwine is standardised first",
        color=MUTED, fontsize=8.8, transform=ax.transAxes, va="top")

fig.text(0.035, 0.035, "silhouette s = (b − a) / max(a, b)        "
         "k-means with n_init = 10 for every k  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day09_choosing_k.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "choosing_k"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
