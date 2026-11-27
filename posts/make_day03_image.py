"""Day 3 post image: logistic regression (sigmoid, log-loss, decision boundary, training)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A"


def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def fit(X, y, lr=0.5, n_iters=3000):
    w, b, hist = np.zeros(X.shape[1]), 0.0, []
    for _ in range(n_iters):
        p = sigmoid(X @ w + b)
        hist.append(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
        w -= lr * X.T @ (p - y) / len(y); b -= lr * np.mean(p - y)
    return w, b, hist


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 3 / 30  ·  Logistic regression", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "A linear score squashed into a probability. Trained with cross-entropy. The gradient is just (p − y)·x.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. sigmoid
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Sigmoid: score → probability", C)
z = np.linspace(-8, 8, 300)
ax.plot(z, sigmoid(z), color=C, lw=2.8)
ax.axhline(0.5, color="#64748B", ls="--", lw=1); ax.axvline(0, color="#64748B", ls="--", lw=1)
ax.text(0.4, 0.42, "z = 0  →  p = 0.5\n(decision boundary)", color=MUTED, fontsize=9.5)
ax.text(-7.6, 0.88, "σ(z) = 1 / (1 + e⁻ᶻ)", color=INK, fontsize=11)
ax.set_xlabel("z = w·x + b", color=MUTED); ax.set_ylabel("p(y = 1 | x)", color=MUTED)

# 2. log-loss vs squared error
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Why cross-entropy, not MSE", A)
p = np.linspace(0.001, 0.999, 300)
ax.plot(p, -np.log(p), color=A, lw=2.6, label="log-loss  −log p")
ax.plot(p, (1 - p) ** 2, color=MUTED, lw=2, ls="--", label="squared error  (1 − p)²")
ax.set_ylim(0, 5); ax.set_xlabel("predicted p for a true y = 1", color=MUTED); ax.set_ylabel("loss", color=MUTED)
ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=9, loc="upper right")
ax.text(0.04, 3.3, "confident and wrong\n= huge penalty", color=A, fontsize=9.5)

# 3. decision boundary on two real features
X, y = load_breast_cancer(return_X_y=True)
names = load_breast_cancer().feature_names
cols = [list(names).index("mean radius"), list(names).index("mean texture")]
X2 = StandardScaler().fit_transform(X[:, cols])
w2, b2, _ = fit(X2, y)
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · A straight-line boundary", B)
gx, gy = np.meshgrid(np.linspace(-2.6, 4, 200), np.linspace(-2.6, 4.2, 200))
P = sigmoid(np.c_[gx.ravel(), gy.ravel()] @ w2 + b2).reshape(gx.shape)
ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="RdYlGn", alpha=0.35)
ax.contour(gx, gy, P, levels=[0.5], colors=INK, linewidths=2)
ax.scatter(*X2[y == 0].T, s=9, color=A, label="malignant (0)")
ax.scatter(*X2[y == 1].T, s=9, color=B, label="benign (1)")
ax.set_xlim(-2.6, 4); ax.set_ylim(-2.6, 4.2)
ax.set_xlabel("mean radius (scaled)", color=MUTED); ax.set_ylabel("mean texture (scaled)", color=MUTED)
ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5, loc="upper right")

# 4. training curve on all 30 features
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
sc = StandardScaler().fit(Xtr)
w4, b4, hist = fit(sc.transform(Xtr), ytr, lr=0.5, n_iters=1000)
from sklearn.metrics import roc_auc_score
pt = sigmoid(sc.transform(Xte) @ w4 + b4)
acc, auc = ((pt > 0.5) == yte).mean(), roc_auc_score(yte, pt)
print("panel4 test acc", acc, "auc", auc)
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Gradient descent converges", C)
ax.plot(np.arange(1, len(hist) + 1), hist, color=C, lw=2.5)
ax.axhline(np.log(2), color="#64748B", ls="--", lw=1); ax.text(30, np.log(2) + 0.02, "start: ln 2 = 0.693", color=MUTED, fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("iteration", color=MUTED); ax.set_ylabel("training log-loss", color=MUTED)
ax.text(12, 0.42, f"held-out test set:\naccuracy {acc:.1%}\nROC-AUC {auc:.3f}", color=INK, fontsize=10)

fig.text(0.035, 0.035, "∂L/∂w = (1/n) Xᵀ(p − y)      ∂L/∂b = mean(p − y)        "
         "Breast-cancer data, 569 tumours, 30 standardised features  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10.5)
out = os.path.join(HERE, "day03_logistic_regression.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
