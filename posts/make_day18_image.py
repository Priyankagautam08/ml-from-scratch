"""Day 18 post image: PCA in practice (how many components, compression, pictures, a warning).

    python posts/make_day18_image.py
Also writes the same figure to notes/figures/pca_in_practice/01_overview.png.
PCA is the guide's from-scratch code; classifiers are scikit-learn's.
"""
import os, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


# ---------- the guide's from-scratch code ----------
class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        var = S ** 2 / (len(X) - 1)                      # eigenvalues of the covariance matrix
        big = np.abs(Vt).argmax(axis=1)                  # fix the sign: largest entry positive
        Vt = Vt * np.sign(Vt[np.arange(len(Vt)), big])[:, None]
        k = self.n_components
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = var[:k] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_


fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 18 / 30  ·  PCA in practice", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "How many components should you keep? It depends on the job: compress, plot, or feed a classifier.", color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

X, y = load_digits(return_X_y=True); full = PCA(64).fit(X); cum = np.cumsum(full.explained_variance_ratio_)
# 1. how many components
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Many rules, many answers", D)
ks = np.arange(1, 65); ax.plot(ks, cum * 100, color=D, lw=2.6); rng = np.random.default_rng(0)
Zs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1); ev = PCA(64).fit(Zs).explained_variance_
null = np.percentile([PCA(64).fit(np.column_stack([rng.permutation(c) for c in Zs.T])).explained_variance_ for _ in range(50)], 95, axis=0)
rules = {"80% of variance": np.argmax(cum >= 0.8) + 1, "90%": np.argmax(cum >= 0.9) + 1, "95%": np.argmax(cum >= 0.95) + 1, "99%": np.argmax(cum >= 0.99) + 1, "parallel analysis": int(np.argmax(ev <= null)), "Kaiser (eigenvalue > 1)": int((ev > 1).sum())}
print(rules, "top1", cum[0], "cum2", cum[1], "cum10", cum[9])
for (name, k), col in zip([(q, rules[q]) for q in ("80% of variance", "90%", "95%", "99%")], (C, C, C, C)):
    ax.plot(k, cum[k - 1] * 100, "o", color=col, ms=7); ax.text(k + 2, cum[k - 1] * 100 - 4.2, f"{name}: k = {k}", color=INK, fontsize=9)
ax.axvline(rules["parallel analysis"], ymax=0.42, color=A, lw=1.6, ls="--"); ax.text(rules["parallel analysis"] + 1.5, 17, f"parallel analysis: k = {rules['parallel analysis']}\n(beats shuffled columns)", color=INK, fontsize=9)
ax.set_xlabel("number of components k", color=MUTED); ax.text(0.03, 0.955, "variance kept (%)", color=MUTED, fontsize=9, transform=ax.transAxes); ax.set_ylim(10, 110)

# 2. compression
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Compress, then rebuild", C); ax.set_xticks([]); ax.set_yticks([])
pick = [int(np.flatnonzero(y == c)[3]) for c in (0, 3, 5, 8)]; levels = [2, 10, 21, 64]
for r_, k in enumerate(levels):
    m = PCA(k).fit(X); Xh = m.inverse_transform(m.transform(X)); rm = np.sqrt(((X - Xh) ** 2).mean()); print("k", k, "rmse", rm, "kept", cum[k - 1])
    for c_, i in enumerate(pick):
        ia = ax.inset_axes([0.03 + c_ * 0.24, 0.775 - r_ * 0.238, 0.22, 0.175]); ia.imshow(Xh[i].reshape(8, 8), cmap="gray", vmin=0, vmax=16); ia.axis("off")
    ax.text(0.5, 0.955 - r_ * 0.238, (f"k = {k}: {cum[k - 1]:.0%} of variance, {64 / k:.0f}× smaller" if k < 64 else "k = 64: the original"), color=INK, fontsize=9, ha="center", transform=ax.transAxes)

# 3. accuracy vs k
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Accuracy stops early", B)
kk = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 61]; folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)); R = {n: [] for n in ("knn", "knn_w", "lr")}
for k in kk:
    s = {n: [] for n in R}
    for tr, te in folds:
        m = PCA(k).fit(X[tr]); a, b = m.transform(X[tr]), m.transform(X[te]); w = np.sqrt(m.explained_variance_)
        s["knn"].append(KNeighborsClassifier(5).fit(a, y[tr]).score(b, y[te])); s["knn_w"].append(KNeighborsClassifier(5).fit(a / w, y[tr]).score(b / w, y[te]))
        s["lr"].append(LogisticRegression(C=0.1, max_iter=5000).fit(a / 16, y[tr]).score(b / 16, y[te]))
    for n in R: R[n].append(np.mean(s[n]))
    print(k, {n: round(R[n][-1], 4) for n in R})
base = np.mean([KNeighborsClassifier(5).fit(X[tr], y[tr]).score(X[te], y[te]) for tr, te in folds]); print("all pixels knn", base)
ax.plot(kk, np.array(R["knn"]) * 100, "o-", color=B, lw=2.4, ms=4.5, label="5-nearest neighbours"); ax.plot(kk, np.array(R["knn_w"]) * 100, "o--", color=A, lw=2, ms=4.5, label="same, after whitening"); ax.plot(kk, np.array(R["lr"]) * 100, "o-", color=D, lw=2, ms=4.5, label="logistic regression")
ax.set_xlabel("number of components k", color=MUTED); ax.set_ylabel("CV accuracy (%)", color=MUTED, labelpad=1); ax.set_ylim(20, 102); ax.legend(loc="lower right", **LEG)

# 4. high variance is not the same as useful
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · PCA never sees the labels", A)
r = np.random.default_rng(0); t = np.repeat([0, 1], 200); P = np.c_[r.normal(0, 4, 400), (2 * t - 1) * 0.9 + r.normal(0, 0.35, 400)]; a_ = np.radians(25); Rr = np.array([[np.cos(a_), np.sin(a_)], [-np.sin(a_), np.cos(a_)]]); P = P @ Rr
m = PCA(2).fit(P); Zp = m.transform(P); cv = lambda F: np.mean([LogisticRegression().fit(F[i], t[i]).score(F[j], t[j]) for i, j in StratifiedKFold(5, shuffle=True, random_state=0).split(F, t)])
p1, p2 = cv(Zp[:, :1]), cv(Zp[:, 1:]); print("ratio", m.explained_variance_ratio_, "acc pc1", p1, "pc2", p2)
for c, col in [(0, A), (1, B)]: ax.scatter(*P[t == c].T, s=9, color=col, lw=0, alpha=0.85)
for k, col, L in [(0, C, 9), (1, INK, 4)]: ax.annotate("", m.mean_ + m.components_[k] * L, m.mean_, arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6, mutation_scale=15))
ax.set_xlim(-12, 12); ax.set_ylim(-19, 20); ax.set_aspect("equal", adjustable="box")
ax.text(0.04, 0.965, f"PC1 (yellow): {m.explained_variance_ratio_[0]:.0%} of variance,\npredicts the class {p1:.0%} of the time\nPC2 (white): {m.explained_variance_ratio_[1]:.0%} of variance,\npredicts it {p2:.0%} of the time", color=INK, fontsize=9, va="top", transform=ax.transAxes)

fig.text(0.035, 0.035, "digits data: 1,797 images, 8×8 = 64 pixels        panel 3: 5-fold cross-validation, PCA refitted inside each fold  ·  github.com/Priyankagautam08/ml-from-scratch", color=MUTED, fontsize=10)
out = os.path.join(HERE, "day18_pca_in_practice.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "pca_in_practice"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
