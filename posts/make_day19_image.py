"""Day 19 post image: neural network forward pass (ReLU bends, initialisation, softmax, the first loss).

    python posts/make_day19_image.py
Also writes the same figure to notes/figures/mlp_forward/01_overview.png.
Uses the guide's from-scratch forward pass; scikit-learn only supplies the digits data.
"""
import os, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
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
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)                 # avoids overflow, changes nothing
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

class MLPClassifier:
    def __init__(self, hidden=32, l2=0.0):
        self.hidden, self.l2 = hidden, l2

    def init_params(self, p, K, rng):
        h = self.hidden
        self.W1 = rng.normal(0, np.sqrt(2 / p), (p, h))  # He initialisation for ReLU
        self.W2 = rng.normal(0, np.sqrt(1 / h), (h, K))
        self.b1, self.b2 = np.zeros(h), np.zeros(K)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        h = np.maximum(0, z1)
        return z1, h, softmax(h @ self.W2 + self.b2)

    def loss(self, X, y):                                # y holds class positions 0..K-1
        p = self.forward(X)[2]
        ce = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()
        return ce + 0.5 * self.l2 * ((self.W1 ** 2).sum() + (self.W2 ** 2).sum())

    def predict_proba(self, X):
        return self.forward(X)[2]


fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 19 / 30  ·  Neural networks: the forward pass", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "A network is a stack of two simple steps: a weighted sum, then a bend. The bends are what let it draw curves.", color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. ReLUs add up to a curve
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Bends add up to a curve", D)
g = np.linspace(-np.pi, np.pi, 600); f = np.sin(g) + 0.3 * g
ax.plot(g, f, color=INK, lw=5, alpha=0.3, label="target curve")
for k, col in [(2, A), (4, C), (16, B)]:
    kn = np.linspace(-np.pi, np.pi, k + 1)[:-1]; Phi = np.c_[np.ones_like(g), np.maximum(0, g[:, None] - kn)]
    fit = Phi @ np.linalg.lstsq(Phi, f, rcond=None)[0]; e = np.sqrt(np.mean((fit - f) ** 2)); print("relu", k, "rmse", e); ax.plot(g, fit, color=col, lw=2, label=f"{k} ReLU units (error {e:.3f})")
ax.set_ylim(-2, 3.4); ax.legend(loc="upper left", **LEG); ax.set_xlabel("x   (output weights by least squares)", color=MUTED)

# 2. activation scale through depth
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Why He initialisation", C)
n_in, depth = 256, 30; Lx = np.arange(0, depth + 1)
for name, sd, col in [("std 0.01", 0.01, D), ("Xavier  √(1/n)", np.sqrt(1 / n_in), A), ("He  √(2/n)", np.sqrt(2 / n_in), B), ("std 0.2", 0.2, MUTED)]:
    runs = []
    for seed in range(5):
        r = np.random.default_rng(seed); h = r.normal(size=(500, n_in)); s_ = [np.sqrt((h ** 2).mean())]
        for _ in range(depth): h = np.maximum(0, h @ r.normal(0, sd, (n_in, n_in))); s_.append(np.sqrt((h ** 2).mean()))
        runs.append(s_)
    m = np.exp(np.mean(np.log(np.maximum(runs, 1e-300)), 0)); print(name, "layer10", m[10], "layer30", m[30]); ax.semilogy(Lx, m, color=col, lw=2.4, label=name)
ax.set_ylim(1e-12, 1e14); ax.set_xlabel("layer (256 ReLU units each)", color=MUTED); ax.legend(loc="upper left", title="starting weights", title_fontproperties=dict(size=8.5), **LEG); ax.get_legend().get_title().set_color(MUTED)
ax.text(0.97, 0.03, "typical output size", color=INK, fontsize=8.5, ha="right", transform=ax.transAxes)

# 3. softmax: naive vs shifted
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Softmax, done safely", B); ax.set_xticks([]); ax.set_yticks([])
z = np.array([2.0, 1.0, 0.1]); cols = [B, C, A]
def naive(v):
    with np.errstate(all="ignore"): e = np.exp(v); return e / e.sum()
rows = [("logits 2, 1, 0.1", z), ("add 1000 to every logit: same answer…", z + 1000)]
for r_, (ttl, v) in enumerate(rows):
    ia = ax.inset_axes([0.08, 0.58 - r_ * 0.37, 0.86, 0.26]); ia.set_facecolor("#0F172A"); p = softmax(v[None])[0]; print(ttl, "naive", naive(v), "safe", p)
    ia.bar(range(3), p, color=cols, width=0.6); ia.set_ylim(0, 1); ia.set_xticks([]); ia.set_yticks([]); [q.set_color("#334155") for q in ia.spines.values()]
    for i, v_ in enumerate(p): ia.text(i, v_ + 0.04, f"{v_:.2f}", color=INK, fontsize=10, ha="center")
    ia.set_title(ttl, color=INK, fontsize=9.5, pad=4)
ax.text(0.5, 0.91, "subtract the largest logit first", color=MUTED, fontsize=9.5, ha="center", transform=ax.transAxes)
ax.text(0.5, 0.085, "…but exp(1002) overflows.\nWithout the shift you get nan, nan, nan", color=A, fontsize=9.5, ha="center", va="center", transform=ax.transAxes)

# 4. the first loss
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Check the very first loss", A)
X, y = load_digits(return_X_y=True); sc = np.logspace(-2, 2, 17)
def first(Xs, mult, seed):
    m = MLPClassifier(64); m.init_params(64, 10, np.random.default_rng(seed)); m.W2 *= mult; return m.loss(Xs, y)
for nm, Xs, col in [("pixels scaled to 0–1", X / 16, B), ("raw pixels 0–16", X, A)]:
    L = np.array([[first(Xs, s_, q) for q in range(10)] for s_ in sc]).mean(1); ax.loglog(sc, L, color=col, lw=2.4, label=nm); print(nm, dict(zip(sc.round(3), L.round(3))))
ax.axhline(np.log(10), color=INK, ls=":", lw=1.4); ax.text(0.011, 1.62, "ln 10 = 2.30: pure guessing", color=INK, fontsize=9)
ax.set_ylim(1, 3e3); ax.set_xlabel("output weights, × the default size", color=MUTED); ax.set_ylabel("loss before any training", color=MUTED, labelpad=-1); ax.legend(loc="upper left", **LEG)

fig.text(0.035, 0.035, "h = max(0, XW₁ + b₁),   p = softmax(hW₂ + b₂),   loss = −mean log p(correct class)  ·  github.com/Priyankagautam08/ml-from-scratch", color=MUTED, fontsize=10)
out = os.path.join(HERE, "day19_mlp_forward.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "mlp_forward"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
