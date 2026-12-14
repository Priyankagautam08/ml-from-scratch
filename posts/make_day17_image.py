"""Day 17 post image: PCA (best direction, variance vs error, scaling, SVD vs covariance).

    python posts/make_day17_image.py
Also writes the same figure to notes/figures/pca/01_overview.png.
Uses the guide's from-scratch PCA; scikit-learn only supplies the wine data.
"""
import os, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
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
fig.text(0.035, 0.93, "Day 17 / 30  ·  PCA", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Find the direction in which the data spreads the most. Keep it, find the next one at a right angle, and drop the rest.", color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

rng = np.random.default_rng(1)
X = rng.multivariate_normal([0, 0], [[3.0, 1.7], [1.7, 1.5]], 150); X -= X.mean(0); m = PCA(2).fit(X)
# 1. directions
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · The direction of most spread", D)
v = m.components_; proj = np.outer(X @ v[0], v[0])
for p, q in zip(X, proj): ax.plot([p[0], q[0]], [p[1], q[1]], color=MUTED, lw=0.6, alpha=0.5)
ax.scatter(*X.T, s=12, color=D, lw=0); ax.scatter(*proj.T, s=7, color=C, lw=0)
for k, col in [(0, C), (1, A)]:
    e = v[k] * 2 * np.sqrt(m.explained_variance_[k]); ax.annotate("", e, (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.8, mutation_scale=16))
    ax.plot([], [], color=col, lw=2.8, label=f"PC{k + 1}: {m.explained_variance_ratio_[k]:.1%} of the variance")
ax.set_xlim(-5.6, 5.6); ax.set_ylim(-8.2, 9.7); ax.set_aspect("equal", adjustable="box"); ax.legend(loc="upper left", **LEG)
ax.set_xlabel("grey lines: what PC2 held, lost if dropped", color=MUTED, fontsize=9)

# 2. variance + error = constant
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Max variance = min error", C)
th = np.linspace(0, 180, 361); U = np.c_[np.cos(np.radians(th)), np.sin(np.radians(th))]
var = ((X @ U.T) ** 2).sum(0) / 149; err = np.array([((X - np.outer(X @ u, u)) ** 2).sum() for u in U]) / 149
ax.plot(th, var, color=C, lw=2.6, label="variance kept"); ax.plot(th, err, color=A, lw=2.6, label="squared error left"); ax.plot(th, var + err, color=INK, lw=1.5, ls="--", label="sum: never changes")
best = np.degrees(np.arctan2(v[0, 1], v[0, 0])) % 180; ax.axvline(best, color=MUTED, ls=":", lw=1.2); ax.text(best + 4, 0.18, f"PC1: {best:.0f}°", color=INK, fontsize=9)
ax.set_ylim(0, (var + err).max() * 1.38); ax.set_xlabel("direction you project onto (degrees)", color=MUTED); ax.legend(loc="upper right", **LEG)
print("best angle", best, "grid best", th[var.argmax()], "sum range", np.ptp(var + err), "ratios", m.explained_variance_ratio_)

# 3. scaling
ax = fig.add_axes([xs[2] + 0.035, Y0, W - 0.035, H]); style(ax, "3 · Scale first", B)
d = load_wine(); raw = PCA(13).fit(d.data); Zs = (d.data - d.data.mean(0)) / d.data.std(0); std = PCA(13).fit(Zs); yy = np.arange(13)
ax.barh(yy - 0.2, np.abs(raw.components_[0]), 0.4, color=A, label=f"raw: PC1 = {raw.explained_variance_ratio_[0]:.1%}"); ax.barh(yy + 0.2, np.abs(std.components_[0]), 0.4, color=B, label=f"scaled: PC1 = {std.explained_variance_ratio_[0]:.1%}")
names = [s.replace("od280/od315_of_diluted_wines", "od280/od315").replace("nonflavanoid_phenols", "nonflavanoids").replace("_", " ") for s in d.feature_names]
ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=7.5); ax.set_ylim(12.6, -3.0); ax.set_xlim(0, 1.05); ax.set_xlabel("|weight| in PC1", color=MUTED); ax.legend(loc="upper right", **LEG)
print("raw", raw.explained_variance_ratio_[:3], "proline", raw.components_[0, 12], "std", std.explained_variance_ratio_[:3].round(4), "max w", np.abs(std.components_[0]).max(), "std dev proline", d.data[:, 12].std(), "next", np.sort(d.data.std(0))[-2])

# 4. SVD vs covariance
ax = fig.add_axes([xs[3] + 0.006, Y0, W, H]); style(ax, "4 · Why use the SVD", A)
true = 10.0 ** -np.arange(0, 13); es, ec = [], []
for seed in range(20):
    r = np.random.default_rng(seed); Q = np.linalg.qr(np.c_[np.ones(200), r.normal(size=(200, 13))])[0][:, 1:]; V = np.linalg.qr(r.normal(size=(13, 13)))[0]
    Y = (Q * true) @ V.T; Y = Y - Y.mean(0)
    es.append(np.abs(np.linalg.svd(Y, compute_uv=False) / true - 1)); ec.append(np.abs(np.sqrt(np.maximum(np.linalg.eigvalsh(Y.T @ Y)[::-1], 0)) / true - 1))
es, ec = np.median(es, 0), np.median(ec, 0); print("svd", es); print("cov", ec)
ax.loglog(true, ec, "o-", color=A, lw=2.2, ms=5, label="eigenvalues of XᵀX"); ax.loglog(true, es, "o-", color=B, lw=2.2, ms=5, label="SVD of X")
ax.axhline(1, color=MUTED, ls=":", lw=1.2); ax.text(0.8, 2.6, "100% wrong", color=INK, fontsize=8.5); ax.invert_xaxis(); ax.set_ylim(1e-17, 1e9); ax.legend(loc="upper left", **LEG)
ax.set_xticks([1, 1e-4, 1e-8, 1e-12]); ax.set_xlabel("true singular value (largest = 1)", color=MUTED); ax.set_ylabel("relative error", color=MUTED, labelpad=0)

fig.text(0.035, 0.035, "X centred = U S Vᵀ,   components = rows of Vᵀ,   variance = S² / (n − 1)        panel 3: wine data, 178 wines, 13 columns  ·  github.com/Priyankagautam08/ml-from-scratch", color=MUTED, fontsize=10)
out = os.path.join(HERE, "day17_pca.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "pca"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
