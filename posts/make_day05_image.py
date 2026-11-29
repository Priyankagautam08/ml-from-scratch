"""Day 5 post image: k-nearest neighbours (choice of k, scaling, curse of dimensionality).

    python posts/make_day05_image.py
Also writes the same figure to notes/figures/knn/01_overview.png.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_wine
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


data = load_wine()
tr, te, ytr, yte = train_test_split(data.data, data.target, test_size=0.3, stratify=data.target, random_state=0)
fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 5 / 30  ·  k-nearest neighbours", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "No training. Store the data, find the k closest points, let them vote. Distance does all the work, so scale it.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1-2. decision regions on two real features
cols = [data.feature_names.index("alcohol"), data.feature_names.index("color_intensity")]
Z = StandardScaler().fit_transform(tr[:, cols])
lo, hi = Z.min(0) - 0.4, Z.max(0) + 0.4
gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
for i, (k, title, col) in enumerate([(1, "1 · k = 1: jagged, overfits", A), (25, "2 · k = 25: smooth", B)]):
    ax = fig.add_axes([xs[i], Y0, W, H]); style(ax, title, col)
    m = KNeighborsClassifier(k).fit(Z, ytr)
    G = m.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contourf(gx, gy, G, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap([A, B, C]), alpha=0.3)
    for c, cc in enumerate([A, B, C]):
        ax.scatter(*Z[ytr == c].T, s=16, color=cc, edgecolor=BG, lw=0.4, label=f"wine {c}")
    ax.set_xlabel("alcohol (scaled)", color=MUTED)
    if i == 0: ax.set_ylabel("color intensity (scaled)", color=MUTED, labelpad=2)
    ax.text(0.04, 0.955, f"training accuracy {m.score(Z, ytr):.0%}", color=INK, fontsize=9.5, transform=ax.transAxes)
    ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8, loc="lower right")

# 3. cross-validated k, raw vs scaled (scaler fitted inside each fold)
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Scaling beats tuning k", C)
ks = list(range(1, 52, 2))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
for name, mk, col in [("scaled", lambda k: make_pipeline(StandardScaler(), KNeighborsClassifier(k)), B),
                      ("raw", lambda k: KNeighborsClassifier(k), A)]:
    sc = [cross_val_score(mk(k), tr, ytr, cv=cv).mean() for k in ks]
    b = int(np.argmax(sc)); test = mk(ks[b]).fit(tr, ytr).score(te, yte)
    print(f"{name}: best k {ks[b]} cv {sc[b]:.3f} test {test:.3f}")
    ax.plot(ks, sc, color=col, lw=2.4); ax.scatter([ks[b]], [sc[b]], color=col, s=50, zorder=3)
    ax.text(5, 0.865 if name == "scaled" else 0.79, f"{name}: best k = {ks[b]}\nheld-out test {test:.1%}", color=col, fontsize=10)
ax.set_ylim(0.6, 1.0); ax.set_xlabel("k", color=MUTED); ax.set_ylabel("cross-validated accuracy", color=MUTED, labelpad=2)
share = ((tr - tr.mean(0)) ** 2).sum(0); share = share[-1] / share.sum()
ax.text(5, 0.625, f"raw distance: one feature (proline)\nholds {share:.1%} of total variance", color=MUTED, fontsize=9)

# 4. distance concentration
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Curse of dimensionality", D)
dims, ratio = [1, 2, 5, 10, 50, 100, 500, 1000], []
for dim in dims:
    r = np.random.default_rng(0)
    q = [np.sqrt(((r.random((500, dim)) - r.random(dim)) ** 2).sum(1)) for _ in range(50)]
    ratio.append(np.mean([v.min() / v.max() for v in q]))
print("nearest/farthest", dict(zip(dims, np.round(ratio, 3))))
ax.plot(dims, ratio, "o-", color=D, lw=2.4); ax.set_xscale("log"); ax.set_ylim(0, 1)
ax.axhline(1, color="#64748B", ls="--", lw=1)
ax.text(1.1, 0.8, f"1000 dims: nearest point\nis {ratio[-1]:.0%} as far as\nthe farthest one", color=INK, fontsize=9.5)
ax.set_xlabel("dimensions", color=MUTED); ax.set_ylabel("nearest / farthest distance", color=MUTED, labelpad=2)

fig.text(0.035, 0.035, "‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b        "
         "Panels 1–3: wine data, 124 train / 54 test. Panel 4: 500 uniform random points  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day05_knn.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "knn"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
