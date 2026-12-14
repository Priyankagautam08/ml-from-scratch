"""Day 15 post image: linear SVM (the margin, hinge loss, the role of C, step sizes).

    python posts/make_day15_image.py
Also writes the same figure to notes/figures/svm/01_overview.png.
Every SVM in the figure is the guide's from-scratch LinearSVM; scikit-learn only gives the reference optimum in panel 4.
"""
import os, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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
class LinearSVM:
    def __init__(self, C=1.0, lr=0.01, n_iters=2000):
        self.C, self.lr, self.n_iters = C, lr, n_iters

    def _objective(self, X, s, w, b):
        return 0.5 * w @ w + self.C * np.maximum(0, 1 - s * (X @ w + b)).mean()

    def fit(self, X, y):
        n, p = X.shape
        s = np.where(y == 1, 1.0, -1.0)                 # {0, 1} -> {-1, +1}
        w, b = np.zeros(p), 0.0
        best = (np.inf, w, b)
        for t in range(self.n_iters):
            active = s * (X @ w + b) < 1                # inside the margin, or wrong
            gw = w - self.C * (s[active] @ X[active]) / n
            gb = -self.C * s[active].sum() / n
            step = self.lr / (1 + self.lr * t)          # decays like 1/t
            w, b = w - step * gw, b - step * gb
            obj = self._objective(X, s, w, b)
            if obj < best[0]:                           # a subgradient step can go uphill
                best = (obj, w, b)
        self.objective_, self.w, self.b = best
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 15 / 30  ·  Linear SVM", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Many lines separate two classes. The SVM picks the one with the widest empty street, and pays a price for every point inside it.", color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. the margin
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · The widest street", D)
P, t = make_blobs(80, centers=[[-1.6, -1.2], [1.6, 1.2]], cluster_std=0.85, random_state=4)
m = LinearSVM(C=10, n_iters=20000).fit(P, t)
gx, gy = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-5, 5, 300))
Z = m.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
ax.contourf(gx, gy, Z, levels=[-1, 1], colors=["#475569"], alpha=0.55)
ax.contour(gx, gy, Z, levels=[-1, 0, 1], colors=[MUTED, INK, MUTED], linestyles=["--", "-", "--"], linewidths=[1.3, 2.2, 1.3])
for c, col in [(0, A), (1, B)]: ax.scatter(*P[t == c].T, s=20, color=col, lw=0)
on = (2 * t - 1) * m.decision_function(P) <= 1.01
ax.scatter(*P[on].T, s=85, facecolors="none", edgecolors=C, lw=1.5, label=f"{on.sum()} support vectors")
ax.set_xlim(-4.6, 4.6); ax.set_ylim(-4.4, 5.6); ax.legend(loc="upper left", **LEG)
ax.text(0.97, 0.87, f"street width 2/‖w‖ = {2 / np.linalg.norm(m.w):.2f}", color=INK, fontsize=9, ha="right", transform=ax.transAxes)
print("panel1 SV", on.sum(), "width", 2 / np.linalg.norm(m.w), "train acc", (m.predict(P) == t).mean())

# 2. losses
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Hinge loss", C)
u = np.linspace(-2, 3, 500)
ax.plot(u, (u < 0) * 1.0, color=MUTED, lw=1.8, ls=":", label="0–1 loss (what we want)")
ax.plot(u, np.maximum(0, 1 - u), color=C, lw=2.8, label="hinge (SVM)")
ax.plot(u, np.log2(1 + np.exp(-u)), color=D, lw=2, label="logistic loss (base 2)")
ax.plot(u, np.maximum(0, 1 - u) ** 2, color=A, lw=1.4, ls="--", label="squared hinge (LinearSVC default)")
ax.axvline(1, color=INK, lw=0.8, ls=":"); ax.set_ylim(-0.1, 4.6); ax.set_xlabel("margin  y · (w·x + b)", color=MUTED)
ax.text(2.1, 0.75, "margin ≥ 1:\nhinge is exactly 0", color=INK, fontsize=8.5, ha="center"); ax.legend(loc="upper right", **LEG)

X, y = load_breast_cancer(return_X_y=True)
a, b, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
sc = StandardScaler().fit(a); a, b = sc.transform(a), sc.transform(b)

# 3. the role of C
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · C sets the price", B)
Cs = [0.3, 1, 3, 10, 30, 100, 300, 1000]; width, inside, tr, te = [], [], [], []
for c in Cs:
    m = LinearSVM(C=c, n_iters=20000).fit(a, ya); g = (2 * ya - 1) * m.decision_function(a)
    width.append(2 / np.linalg.norm(m.w)); inside.append((g < 1).mean()); tr.append((m.predict(a) == ya).mean()); te.append((m.predict(b) == yb).mean())
    print(f"C {c} width {width[-1]:.2f} inside {inside[-1]:.3f} train {tr[-1]:.4f} test {te[-1]:.4f}")
ax.plot(Cs, np.array(inside) * 100, "o-", color=A, lw=2.2, ms=5, label="% of training points inside the street")
ax.plot(Cs, np.array(width) * 10, "o-", color=B, lw=2.2, ms=5, label="street width (× 10)")
ax.set_xscale("log"); ax.set_xlabel("C  (price of a violation)", color=MUTED); ax.set_ylim(0, 78); ax.legend(loc="upper right", **LEG)
ax.text(0.95, 0.72, f"test accuracy {min(te):.1%} to {max(te):.1%}\nacross the whole range", color=INK, fontsize=9, ha="right", transform=ax.transAxes)

# 4. convergence of the subgradient method
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Step size: speed vs floor", A)
s = 2 * ya - 1.0; Cv = 10.0; ref = SVC(C=Cv / len(a), kernel="linear", tol=1e-9).fit(a, ya)
obj = lambda w, b0: 0.5 * w @ w + Cv * np.maximum(0, 1 - s * (a @ w + b0)).mean()
opt = obj(ref.coef_[0], ref.intercept_[0])
for name, f, col in [("fixed 0.1", lambda k: 0.1, A), ("fixed 0.01", lambda k: 0.01, C), ("fixed 0.001", lambda k: 0.001, D), ("0.01 / (1 + 0.01 t)", lambda k: 0.01 / (1 + 0.01 * k), B)]:
    w, b0, h, best = np.zeros(a.shape[1]), 0.0, [], np.inf
    for k in range(20000):
        v = s * (a @ w + b0) < 1; st = f(k)
        w, b0 = w - st * (w - Cv * (s[v] @ a[v]) / len(a)), b0 + st * Cv * s[v].sum() / len(a)
        best = min(best, obj(w, b0)); h.append(best / opt - 1)
    print(name, "gap at 2000 and 20000:", f"{h[1999]:.2e} {h[-1]:.2e}")
    ax.plot(np.arange(1, 20001), h, color=col, lw=2.2, label=name)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("iteration", color=MUTED); ax.set_ylabel("best objective so far: gap to optimum", color=MUTED, labelpad=1)
ax.set_ylim(3e-6, 300); ax.legend(loc="upper right", **LEG)

fig.text(0.035, 0.035, "minimise ½‖w‖² + C · mean(max(0, 1 − y(w·x + b)))        panels 3–4: breast-cancer data, standardised, 426 train / 143 test  ·  github.com/Priyankagautam08/ml-from-scratch", color=MUTED, fontsize=10)
out = os.path.join(HERE, "day15_linear_svm.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "svm"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
