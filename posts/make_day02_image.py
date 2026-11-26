"""Day 2 post image: ridge vs lasso (geometry + coefficient paths)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, RIDGE, LASSO, LOSS = "#0F172A", "#F8FAFC", "#94A3B8", "#2A9D8F", "#E76F51", "#E9C46A"

X, y = load_diabetes(return_X_y=True)
X = StandardScaler().fit_transform(X); y = y - y.mean()

fig = plt.figure(figsize=(13.5, 7.2), facecolor=BG)
fig.text(0.04, 0.93, "Day 2 / 30  ·  Ridge vs Lasso", color=INK, fontsize=26, weight="bold")
fig.text(0.04, 0.875, "Same linear model, one extra penalty term. L2 shrinks weights. L1 sets some to exactly zero.",
         color=MUTED, fontsize=13)

def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=13, weight="bold", pad=8)

# 1. geometry
ax = fig.add_axes([0.04, 0.12, 0.27, 0.66]); style(ax, "Why lasso gives zeros", INK)
b = np.linspace(-2, 3.2, 300); B1, B2 = np.meshgrid(b, b)
c = np.array([1.2, 2.0]); A = np.array([[0.35, 0.15], [0.15, 1.2]])
D = np.stack([B1 - c[0], B2 - c[1]], -1); Q = np.einsum("...i,ij,...j", D, A, D)
t = np.linspace(0, 2 * np.pi, 20000); circ = np.c_[np.cos(t), np.sin(t)]
dia = circ / (np.abs(circ).sum(1, keepdims=True))
q = lambda P: np.einsum("ni,ij,nj->n", P - c, A, P - c)
pr, pl = circ[q(circ).argmin()], dia[q(dia).argmin()]
ax.contour(B1, B2, Q, levels=[0.15, q(pr[None])[0]], colors=RIDGE, linewidths=1.2, linestyles="--")
ax.contour(B1, B2, Q, levels=[q(pl[None])[0]], colors=LASSO, linewidths=1.2, linestyles="--")
ax.contour(B1, B2, Q, levels=[0.05, 0.15], colors=LOSS, linewidths=1, alpha=0.8)
ax.fill(circ[:, 0], circ[:, 1], color=RIDGE, alpha=0.18); ax.plot(circ[:, 0], circ[:, 1], color=RIDGE, lw=2)
ax.fill([1, 0, -1, 0], [0, 1, 0, -1], color=LASSO, alpha=0.25); ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color=LASSO, lw=2)
ax.scatter(*c, color=LOSS, s=40, zorder=3); ax.text(c[0] + 0.1, c[1] + 0.1, "OLS", color=LOSS, fontsize=10)
ax.scatter(*pl, color=LASSO, s=70, zorder=4, edgecolor="white"); ax.annotate("lasso hits a corner:\nβ₁ = 0 exactly", xy=pl, xytext=(-1.5, -1.45), color=LASSO, fontsize=10, arrowprops=dict(arrowstyle="->", color=LASSO, lw=1))
ax.scatter(*pr, color=RIDGE, s=70, zorder=4, edgecolor="white"); ax.annotate("ridge: both shrunk,\nneither zero", xy=pr, xytext=(1.1, -0.9), color=RIDGE, fontsize=10, arrowprops=dict(arrowstyle="->", color=RIDGE, lw=1))
print("lasso", pl.round(3), "ridge", pr.round(3))
ax.axhline(0, color="#475569", lw=0.8); ax.axvline(0, color="#475569", lw=0.8)
ax.set_xlim(-1.6, 3); ax.set_ylim(-1.6, 3); ax.set_aspect("equal")
ax.set_xlabel("β₁", color=MUTED); ax.set_ylabel("β₂", color=MUTED)

# 2 & 3. coefficient paths
alphas_r = np.logspace(-2, 4, 80); alphas_l = np.logspace(-2, 1.7, 80)
cr = np.array([Ridge(alpha=a).fit(X, y).coef_ for a in alphas_r])
cl = np.array([Lasso(alpha=a, max_iter=20000).fit(X, y).coef_ for a in alphas_l])
cols = plt.cm.viridis(np.linspace(0.15, 0.95, X.shape[1]))
for k, (pos, al, co, title, color, lab) in enumerate([
        ([0.38, 0.12, 0.27, 0.66], alphas_r, cr, "Ridge (L2): shrinks smoothly", RIDGE, "α  (penalty strength)"),
        ([0.70, 0.12, 0.27, 0.66], alphas_l, cl, "Lasso (L1): drops features", LASSO, "α  (penalty strength)")]):
    ax = fig.add_axes(pos); style(ax, title, color)
    for j in range(X.shape[1]): ax.plot(al, co[:, j], color=cols[j], lw=1.8)
    ax.set_xscale("log"); ax.axhline(0, color="#64748B", lw=0.8)
    ax.set_xlabel(lab, color=MUTED); ax.set_ylabel("coefficient" if k == 0 else "", color=MUTED)

fig.text(0.04, 0.035, "min ‖y − Xβ‖²  +  λ‖β‖²  (ridge)     |     min ‖y − Xβ‖²  +  λ‖β‖₁  (lasso)        "
         "Diabetes data, 10 standardised features  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10.5)
out = os.path.join(HERE, "day02_ridge_lasso.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
