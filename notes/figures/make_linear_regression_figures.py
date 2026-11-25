"""Regenerates the figures used in notes/01_linear_regression.md.

    python notes/figures/make_linear_regression_figures.py
"""
import inspect
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn import linear_model

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "linear_regression")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, RED, GREY, TEAL = "#2F6F8F", "#E76F51", "#C0392B", "#8A8A8A", "#2A9D8F"
rng = np.random.default_rng(3)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Concept: points, fitted line, residuals -----------------------------------
x = np.sort(rng.uniform(0, 10, 14))
y = 1.5 + 0.8 * x + rng.normal(0, 1.1, x.size)
w, b = np.polyfit(x, y, 1)
fig, ax = plt.subplots(figsize=(8, 5))
xx = np.linspace(-0.3, 10.3, 50)
ax.plot(xx, w * xx + b, color=BLUE, lw=2.5, label=f"fitted line  ŷ = {w:.2f}·x + {b:.2f}")
for xi, yi in zip(x, y):
    ax.plot([xi, xi], [yi, w * xi + b], color=RED, lw=1.4, alpha=0.8)
ax.scatter(x, y, color=ORANGE, s=55, zorder=3, edgecolor="white", label="data (xᵢ, yᵢ)")
i = int(np.argmax(y - (w * x + b)))  # the point furthest above the line
ax.annotate("residual  rᵢ = yᵢ − ŷᵢ", xy=(x[i], (y[i] + w * x[i] + b) / 2), xytext=(x[i] - 6.3, y[i] + 1.6),
            arrowprops=dict(arrowstyle="->", color=RED), color=RED)
ax.annotate("slope w: change in ŷ\nper 1-unit change in x", xy=(7.5, w * 7.5 + b), xytext=(6.6, 2.2),
            arrowprops=dict(arrowstyle="->", color=BLUE), color=BLUE)
ax.annotate("intercept b\n(ŷ when x = 0)", xy=(0, b), xytext=(0.6, b + 4.2),
            arrowprops=dict(arrowstyle="->", color=BLUE), color=BLUE)
ax.set_xlabel("feature x"); ax.set_ylabel("target y")
ax.set_title("Linear regression: choose w, b to minimise the sum of squared red lengths")
ax.legend(loc="upper left", frameon=False)
save(fig, "01_concept.png")

# 2. Gradient descent on the loss surface --------------------------------------
xs = (x - x.mean()) / x.std()
W, B = np.meshgrid(np.linspace(-1.5, 5.5, 200), np.linspace(-2, 14, 200))
L = ((W[..., None] * xs + B[..., None] - y) ** 2).mean(-1) / 2
path, losses = [], []
wg, bg, lr = -1.0, 0.0, 0.15
for _ in range(40):
    r = wg * xs + bg - y
    path.append((wg, bg)); losses.append(0.5 * np.mean(r ** 2))
    wg -= lr * np.mean(r * xs); bg -= lr * np.mean(r)
path = np.array(path)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
cs = ax[0].contour(W, B, L, levels=np.geomspace(L.min() + 0.05, L.max(), 14), cmap="viridis")
ax[0].plot(path[:, 0], path[:, 1], "o-", color=ORANGE, ms=4, lw=1.5, label="gradient-descent steps")
ax[0].scatter(*path[-1], color=RED, s=80, zorder=3, label="minimum (= closed-form solution)")
ax[0].set_xlabel("w (slope)"); ax[0].set_ylabel("b (intercept)")
ax[0].set_title("Loss surface is a bowl (convex): one global minimum")
ax[0].legend(frameon=False, loc="upper right")
ax[1].plot(losses, color=BLUE, lw=2)
ax[1].set_xlabel("iteration"); ax[1].set_ylabel("loss  ½·mean(r²)")
ax[1].set_title("Loss falls every step when the learning rate is right")
save(fig, "02_gradient_descent.png")

# 3. Residual diagnostics: good vs bad -----------------------------------------
n = 220
xg = rng.uniform(0, 10, n)
cases = {
    "Good fit: random scatter around 0": 2 + 1.2 * xg + rng.normal(0, 1, n),
    "Curved pattern: relationship is non-linear": 2 + 0.25 * xg ** 2 + rng.normal(0, 1, n),
    "Funnel: variance grows (heteroscedastic)": 2 + 1.2 * xg + rng.normal(0, 0.15 + 0.35 * xg, n),
}
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
for j, (title, yy) in enumerate(cases.items()):
    ww, bb = np.polyfit(xg, yy, 1)
    fitted = ww * xg + bb; res = yy - fitted
    ax[0, j].scatter(fitted, res, s=12, alpha=0.6, color=TEAL if j == 0 else ORANGE)
    ax[0, j].axhline(0, color=GREY, lw=1)
    ax[0, j].set_title(title, fontsize=11); ax[0, j].set_xlabel("fitted ŷ"); ax[0, j].set_ylabel("residual")
    stats.probplot(res, dist="norm", plot=ax[1, j])
    ax[1, j].get_lines()[0].set(color=TEAL if j == 0 else ORANGE, markersize=3)
    ax[1, j].get_lines()[1].set(color=GREY)
    ax[1, j].set_title("Q-Q plot of residuals", fontsize=11)
fig.suptitle("Always look at residuals: patterns mean the linear model is missing something", y=1.0)
fig.tight_layout()
save(fig, "03_residual_diagnostics.png")

# 4. Metrics on one example ----------------------------------------------------
yt = np.array([3.0, 5.0, 7.5, 9.0, 12.0, 14.0])
yp = np.array([3.5, 4.6, 8.4, 8.6, 11.0, 15.2])
mse = np.mean((yt - yp) ** 2); mae = np.mean(np.abs(yt - yp))
r2 = 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot([2, 15], [2, 15], color=GREY, ls="--", label="perfect prediction (ŷ = y)")
ax.scatter(yt, yp, s=70, color=BLUE, zorder=3)
for a, p in zip(yt, yp):
    ax.plot([a, a], [a, p], color=RED, lw=1.5)
ax.set_xlabel("actual y"); ax.set_ylabel("predicted ŷ")
ax.set_title("Predicted vs actual: errors are the red gaps")
ax.text(9.6, 4.2, f"MAE  = {mae:.2f}\nMSE  = {mse:.2f}\nRMSE = {np.sqrt(mse):.2f}\nR²   = {r2:.3f}",
        family="monospace", bbox=dict(boxstyle="round", fc="#F4F6F8", ec=GREY))
ax.legend(frameon=False, loc="upper left")
save(fig, "04_metrics.png")

# 5. scikit-learn parameter card ------------------------------------------------
MEANING = {
    "fit_intercept": "learn the bias b (set False only if data is already centred)",
    "copy_X": "work on a copy of X instead of overwriting it",
    "tol": "stopping tolerance for the solver",
    "n_jobs": "CPU cores to use (multi-target problems)",
    "positive": "force all coefficients to be ≥ 0",
    "alpha": "regularisation strength (bigger = more shrinkage)",
    "max_iter": "maximum solver iterations",
    "solver": "auto, svd, cholesky, lsqr, sag, saga…",
    "random_state": "seed for stochastic solvers",
    "l1_ratio": "mix of L1 vs L2 (1 = Lasso, 0 = Ridge)",
    "selection": "coordinate order: cyclic or random",
    "warm_start": "reuse previous solution as the starting point",
    "precompute": "precompute the Gram matrix XᵀX",
    "loss": "squared_error, huber, epsilon_insensitive…",
    "penalty": "l2, l1, elasticnet or None",
    "learning_rate": "step-size schedule: constant, optimal, invscaling, adaptive",
    "eta0": "initial learning rate",
    "early_stopping": "stop when validation score stops improving",
}
models = [("LinearRegression", "ordinary least squares, closed form"),
          ("Ridge", "least squares + α‖w‖²  (L2)"),
          ("Lasso", "least squares + α‖w‖₁  (L1, sparse)"),
          ("SGDRegressor", "stochastic gradient descent, huge data")]
blocks = []
for name, desc in models:
    params = [(k, v.default) for k, v in inspect.signature(getattr(linear_model, name).__init__).parameters.items()
              if k != "self" and k in MEANING]
    blocks.append((name, desc, params))
rows = sum(len(p) + 2.2 for _, _, p in blocks) + 1.5
fig, ax = plt.subplots(figsize=(12, 0.36 * rows))
ax.set_xlim(0, 1); ax.set_ylim(rows, 0); ax.axis("off")
ax.text(0.01, 0.6, "scikit-learn linear regression models: key parameters "
        f"(defaults from scikit-learn {__import__('sklearn').__version__})", fontsize=13.5, weight="bold", va="center")
r = 1.5
for name, desc, params in blocks:
    h = len(params) + 1.6
    ax.add_patch(plt.Rectangle((0.005, r - 0.2), 0.99, h, fc="#F6F8FA", ec="#D0D7DE"))
    ax.text(0.02, r + 0.45, name, fontsize=12.5, weight="bold", color=BLUE, family="monospace", va="center")
    ax.text(0.30, r + 0.45, desc, fontsize=11, color="#444", va="center")
    for j, (k, d) in enumerate(params):
        yy = r + 1.4 + j
        ax.text(0.04, yy, f"{k} = {d!r}", fontsize=10.5, family="monospace", color="#1b1b1b", va="center")
        ax.text(0.40, yy, MEANING[k], fontsize=10.5, color="#444", va="center")
    r += h + 0.6
save(fig, "05_sklearn_parameters.png")
print("figures written to", OUT)
