"""Day 16 post image: kernels and duality (lifting, support vectors, gamma, C and gamma together).

    python posts/make_day16_image.py
Also writes the same figure to notes/figures/kernels/01_overview.png.
Every SVM in the figure is the guide's from-scratch KernelSVM (SMO on the dual).
"""
import os, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import StratifiedKFold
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
def rbf(A, B, gamma):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))

class KernelSVM:
    def __init__(self, C=1.0, gamma=1.0, tol=1e-3, max_iter=100_000):
        self.C, self.gamma, self.tol, self.max_iter = C, gamma, tol, max_iter

    def fit(self, X, y):
        s = np.where(y == 1, 1.0, -1.0)
        K = rbf(X, X, self.gamma)
        a = np.zeros(len(s))
        grad = -np.ones(len(s))                          # gradient of 1/2 a'Qa - sum(a)
        for self.n_iter_ in range(self.max_iter):
            v = -s * grad
            up = np.where(s > 0, a < self.C, a > 0)      # s*a can still go up
            low = np.where(s > 0, a > 0, a < self.C)     # s*a can still go down
            i = np.argmax(np.where(up, v, -np.inf))
            j = np.argmin(np.where(low, v, np.inf))
            if v[i] - v[j] < self.tol:                   # optimal: no pair left to improve
                break
            step = (v[i] - v[j]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            room_i = self.C - a[i] if s[i] > 0 else a[i]
            room_j = a[j] if s[j] > 0 else self.C - a[j]
            step = min(step, room_i, room_j)             # stay inside the box [0, C]
            a[i] = self.C if (step == room_i and s[i] > 0) else 0.0 if step == room_i else a[i] + s[i] * step
            a[j] = 0.0 if (step == room_j and s[j] > 0) else self.C if step == room_j else a[j] - s[j] * step
            grad += s * step * (K[:, i] - K[:, j])
        self.b = (v[i] + v[j]) / 2
        sv = a > 0
        self.support_, self.alpha_ = np.flatnonzero(sv), a[sv]
        self.X_sv, self.coef_ = X[sv], a[sv] * s[sv]     # only support vectors are kept
        return self

    def decision_function(self, X):
        return rbf(X, self.X_sv, self.gamma) @ self.coef_ + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 16 / 30  ·  Kernels and the dual", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "The dual SVM only needs dot products between points. Swap the dot product for a kernel, and a straight line becomes a curve.", color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. lifting
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Lift, then cut flat", D); ax.set_xticks([]); ax.set_yticks([])
P, t = make_circles(200, noise=0.09, factor=0.4, random_state=0); r2 = (P ** 2).sum(1)
i1 = ax.inset_axes([0.14, 0.55, 0.8, 0.39]); i2 = ax.inset_axes([0.14, 0.075, 0.8, 0.36])
cut = (r2[t == 1].max() + r2[t == 0].min()) / 2; print("lift separable:", r2[t == 1].max() < r2[t == 0].min(), "cut", cut)
for ia in (i1, i2): ia.set_facecolor("#0F172A"); ia.tick_params(colors=MUTED, labelsize=8); [q.set_color("#334155") for q in ia.spines.values()]
for c, col in [(0, A), (1, B)]: i1.scatter(*P[t == c].T, s=9, color=col, lw=0); i2.scatter(P[t == c, 0], r2[t == c], s=9, color=col, lw=0)
i2.axhline(cut, color=INK, lw=2); th = np.linspace(0, 2 * np.pi, 200); i1.plot(np.sqrt(cut) * np.cos(th), np.sqrt(cut) * np.sin(th), color=INK, lw=2)
i1.set_title("no straight line works in (x₁, x₂)", color=INK, fontsize=9, pad=3); i2.set_title("add x₁² + x₂²: a flat cut works", color=INK, fontsize=9, pad=3); i2.set_xlabel("x₁", color=MUTED, fontsize=8, labelpad=0)

X, y = make_moons(300, noise=0.3, random_state=0); Xt, yt = make_moons(2000, noise=0.3, random_state=1)

# 2. support vectors
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Only some points matter", C)
m = KernelSVM(C=1, gamma=1).fit(X, y)
gx, gy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-2.3, 3.3, 250)); Z = m.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
ax.contourf(gx, gy, Z, levels=[-1, 1], colors=["#475569"], alpha=0.5); ax.contour(gx, gy, Z, levels=[0], colors=[INK], linewidths=2.2)
for c, col in [(0, A), (1, B)]: ax.scatter(*X[y == c].T, s=12, color=col, lw=0, alpha=0.9)
free = m.alpha_ < m.C - 1e-9
ax.scatter(*X[m.support_[~free]].T, s=48, facecolors="none", edgecolors=MUTED, lw=0.9, label=f"α = C: {np.sum(~free)} points (inside or wrong)")
ax.scatter(*X[m.support_[free]].T, s=62, facecolors="none", edgecolors=C, lw=1.8, label=f"0 < α < C: {free.sum()} points (on the edge)")
ax.set_ylim(-2.3, 3.3); ax.legend(loc="upper right", framealpha=1, **LEG); ax.text(0.03, 0.025, f"{300 - len(m.alpha_)} of 300 have α = 0: delete them,\nthe boundary stays the same", color=INK, fontsize=8.5, bbox=dict(facecolor="#1E293B", edgecolor="#334155", pad=3), transform=ax.transAxes)
keep = np.sort(m.support_); m2 = KernelSVM(C=1, gamma=1, tol=1e-9).fit(X[keep], y[keep]); m1 = KernelSVM(C=1, gamma=1, tol=1e-9).fit(X, y)
print("free", free.sum(), "bound", np.sum(~free), "zero", 300 - len(m.alpha_), "refit on SVs: max change", np.abs(m1.decision_function(Xt) - m2.decision_function(Xt)).max(), "test", (m.predict(Xt) == yt).mean())

# 3. gamma
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · γ sets the reach", B)
gs = np.logspace(-3, 3, 19); tr, te, sv = [], [], []
for g in gs:
    m = KernelSVM(C=1, gamma=g).fit(X, y); tr.append((m.predict(X) == y).mean()); te.append((m.predict(Xt) == yt).mean()); sv.append(len(m.alpha_) / 300)
    print(f"gamma {g:.3g} train {tr[-1]:.3f} test {te[-1]:.3f} sv {sv[-1]:.2f}")
ax.plot(gs, tr, color=A, lw=2.2, label="train accuracy"); ax.plot(gs, te, color=B, lw=2.6, label="test accuracy"); ax.plot(gs, sv, color=MUTED, lw=1.5, ls="--", label="share of support vectors")
ax.set_xscale("log"); ax.set_xlabel("γ  (C = 1)", color=MUTED); ax.set_ylim(0.2, 1.24); ax.legend(loc="upper left", **LEG)
ax.text(0.0013, 0.225, "too smooth", color=INK, fontsize=9); ax.text(700, 0.225, "memorises", color=INK, fontsize=9, ha="right")

# 4. C and gamma together
ax = fig.add_axes([xs[3] + 0.005, Y0, W, H]); style(ax, "4 · Tune C and γ together", A)
Cs, Gs = [0.01, 0.1, 1, 10, 100, 1000], [0.01, 0.1, 1, 10, 100]; folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
cv = np.array([[np.mean([(KernelSVM(c, g).fit(X[i], y[i]).predict(X[j]) == y[j]).mean() for i, j in folds]) for g in Gs] for c in Cs])
ax.imshow(cv, cmap="viridis", aspect="auto", vmin=0.75, vmax=0.93)
bi = np.unravel_index(cv.argmax(), cv.shape)
for i in range(len(Cs)):
    for j in range(len(Gs)): ax.text(j, i, f"{cv[i, j]:.1%}"[:-1], color="black" if cv[i, j] > 0.86 else INK, fontsize=9.5, ha="center", va="center", weight="bold" if (i, j) == bi else "normal")
ax.add_patch(plt.Rectangle((bi[1] - 0.5, bi[0] - 0.5), 1, 1, fill=False, edgecolor=A, lw=3))
ax.set_xticks(range(len(Gs))); ax.set_xticklabels(Gs); ax.set_yticks(range(len(Cs))); ax.set_yticklabels(Cs, fontsize=8); ax.set_xlabel("γ   (cells: 5-fold CV accuracy, %)", color=MUTED); ax.set_ylabel("C", color=MUTED, labelpad=-2)
bm = KernelSVM(Cs[bi[0]], Gs[bi[1]]).fit(X, y); print("cv\n", cv.round(3), "best C", Cs[bi[0]], "gamma", Gs[bi[1]], "test", (bm.predict(Xt) == yt).mean())
lin = __import__("sklearn.svm", fromlist=["SVC"]).SVC(kernel="linear").fit(X, y); print("linear test", lin.score(Xt, yt))

fig.text(0.035, 0.035, "k(x, z) = exp(−γ‖x − z‖²)        panels 2–4: two moons, noise 0.3, 300 train / 2,000 test  ·  github.com/Priyankagautam08/ml-from-scratch", color=MUTED, fontsize=10)
out = os.path.join(HERE, "day16_kernels.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "kernels"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
