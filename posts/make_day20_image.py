"""Day 20 post image: backpropagation (gradient checking, vanishing gradients, learning rate).

    python posts/make_day20_image.py
Also writes the same figure to notes/figures/backprop/01_overview.png.
Uses the guide's from-scratch MLPClassifier; scikit-learn only supplies the digits data.
"""
import os, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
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
    def __init__(self, hidden=32, lr=0.1, epochs=500, seed=0, batch_size=None, l2=0.0):
        self.hidden, self.lr, self.epochs, self.seed = hidden, lr, epochs, seed
        self.batch_size, self.l2 = batch_size, l2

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

    def gradients(self, X, y):
        n = len(y)
        z1, h, p = self.forward(X)
        d2 = p.copy()
        d2[np.arange(n), y] -= 1                         # p - onehot(y)
        d2 /= n
        d1 = (d2 @ self.W2.T) * (z1 > 0)                 # back through W2, then the ReLU
        return {"W1": X.T @ d1 + self.l2 * self.W1, "b1": d1.sum(axis=0),
                "W2": h.T @ d2 + self.l2 * self.W2, "b2": d2.sum(axis=0)}

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.classes_, y = np.unique(y, return_inverse=True)
        self.init_params(X.shape[1], len(self.classes_), rng)
        n = len(y); size = self.batch_size or n
        self.history_ = []
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, size):
                i = order[start:start + size]
                for name, g in self.gradients(X[i], y[i]).items():
                    setattr(self, name, getattr(self, name) - self.lr * g)
            self.history_.append(self.loss(X, y))
        return self

    def predict_proba(self, X):
        return self.forward(X)[2]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 20 / 30  ·  Backpropagation", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Run the network forward, then send the error backward. Each layer multiplies by its own slope. That is the chain rule, reused.", color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

X, y = load_digits(return_X_y=True); X = X / 16; a, b, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
def numeric(m, name, idx, eps, central=True):
    P = getattr(m, name); out = []
    for i in idx:
        old = P[i]; P[i] = old + eps; up = m.loss(a[:200], ya[:200])
        if central: P[i] = old - eps; dn = m.loss(a[:200], ya[:200]); out.append((up - dn) / (2 * eps))
        else: P[i] = old; out.append((up - m.loss(a[:200], ya[:200])) / eps)
        P[i] = old
    return np.array(out)
rel = lambda u, v: np.linalg.norm(u - v) / (np.linalg.norm(u) + np.linalg.norm(v))
r = np.random.default_rng(0); m = MLPClassifier(16); m.init_params(64, 10, r); G = m.gradients(a[:200], ya[:200])
live = np.argwhere(np.abs(G["W1"]) > 1e-5); idx = [tuple(q) for q in r.permutation(live)[:60]]; exact = np.array([G["W1"][i] for i in idx])

# 1. step size of the numerical gradient
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Check it with numbers", D)
E = 10.0 ** np.arange(-13, 0.1, 0.5); fw = [rel(numeric(m, "W1", idx, e, False), exact) for e in E]; ce = [rel(numeric(m, "W1", idx, e), exact) for e in E]
ax.loglog(E, fw, color=A, lw=2.4, label="one-sided difference"); ax.loglog(E, ce, color=B, lw=2.4, label="central difference")
print("best fwd", min(fw), E[np.argmin(fw)], "best central", min(ce), E[np.argmin(ce)], "at 1e-5", ce[16], "eps", E[16], "fwd 1e-5", fw[16])
ax.set_ylim(1e-12, 300); ax.set_xlabel("step ε", color=MUTED); ax.text(0.03, 0.83, "relative gap to backprop", color=MUTED, fontsize=8.5, transform=ax.transAxes); ax.legend(loc="upper right", **LEG)
ax.text(0.03, 0.05, "too small: rounding", color=INK, fontsize=8.5, transform=ax.transAxes); ax.text(0.97, 0.05, "too big: ReLU corners", color=INK, fontsize=8.5, ha="right", transform=ax.transAxes)

# 2. the check catches bugs
ax = fig.add_axes([xs[1] + 0.034, Y0, W - 0.034, H]); style(ax, "2 · It catches real bugs", C)
Xb, yb_ = a[:200], ya[:200]; z1, h, p = m.forward(Xb); d2 = p.copy(); d2[np.arange(200), yb_] -= 1; d2 /= 200
full = lambda d1: np.array([(Xb.T @ d1)[i] for i in idx]); num = numeric(m, "W1", idx, 1e-5)
bugs = {"correct": full((d2 @ m.W2.T) * (z1 > 0)), "no ReLU mask": full(d2 @ m.W2.T), "forgot ÷ n": full(200 * (d2 @ m.W2.T) * (z1 > 0)), "wrong sign": full(-(d2 @ m.W2.T) * (z1 > 0)), "used h, not\n(z₁ > 0)": full((d2 @ m.W2.T) * h)}
vals = [rel(v, num) for v in bugs.values()]; print({k.replace("\n", " "): v for k, v in zip(bugs, vals)})
ax.barh(range(5), np.log10(vals) + 12, color=[B] + [A] * 4, height=0.6); ax.set_yticks(range(5)); ax.set_yticklabels(list(bugs), fontsize=8); ax.set_ylim(4.7, -0.7)
for i, v in enumerate(vals): ax.text(np.log10(v) + 12 + 0.25, i, f"{v:.0e}" if v < 1e-3 else f"{v:.2f}", color=INK, fontsize=9.5, va="center")
ax.set_xlim(0, 16); ax.set_xticks([0, 4, 8, 12]); ax.set_xticklabels(["1e-12", "1e-8", "1e-4", "1"]); ax.set_xlabel("relative gap to the numerical gradient", color=MUTED)

# 3. gradients through depth
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Vanishing gradients", B)
def depth_grad(kind, seed, L=20, n=64):
    q = np.random.default_rng(seed); sd = np.sqrt((2 if kind == "ReLU" else 1) / n); Ws = [q.normal(0, sd, (n, n)) for _ in range(L)]; Wo = q.normal(0, np.sqrt(1 / n), (n, 10))
    v = (a[:300] - a.mean(0)) / (a.std(0) + 1e-2); acts = [v]; slopes = []
    for w_ in Ws:
        u = acts[-1] @ w_
        if kind == "ReLU": acts.append(np.maximum(0, u)); slopes.append((u > 0) * 1.0)
        else: s_ = 1 / (1 + np.exp(-u)); acts.append(s_); slopes.append(s_ * (1 - s_))
    p = softmax(acts[-1] @ Wo); d = p; d[np.arange(300), ya[:300]] -= 1; d = d / 300 @ Wo.T; out = []
    for l in range(L - 1, -1, -1): d = d * slopes[l]; out.append(np.linalg.norm(acts[l].T @ d)); d = d @ Ws[l].T
    return out[::-1]
for kind, col in [("sigmoid", A), ("ReLU", B)]:
    g = np.exp(np.mean(np.log([depth_grad(kind, s_) for s_ in range(10)]), 0)); print(kind, "first", g[0], "last", g[-1], "ratio", g[0] / g[-1]); ax.semilogy(range(1, 21), g, "o-", color=col, lw=2.2, ms=4, label=f"{kind}" + ("  (He start)" if kind == "ReLU" else "  (Xavier start)"))
ax.set_xlabel("layer (1 = closest to the input)", color=MUTED); ax.set_ylabel("size of the gradient", color=MUTED, labelpad=-1); ax.legend(loc="lower right", **LEG); ax.set_xticks([1, 5, 10, 15, 20])

# 4. learning rate
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Learning rate", A)
for lr, col in [(0.01, D), (0.1, C), (1.0, B), (5.0, A)]:
    q = MLPClassifier(32, lr=lr, epochs=500).fit(a, ya); acc = (q.predict(b) == yb).mean(); print("lr", lr, "loss", q.history_[-1], "max", max(q.history_), "test", acc, "train", (q.predict(a) == ya).mean())
    ax.semilogy(range(1, 501), q.history_, color=col, lw=2, label=f"lr {lr:g}: test {acc:.1%}")
ax.set_xscale("log"); ax.set_ylim(3e-3, 300); ax.set_xlabel("epoch (full batch)", color=MUTED); ax.set_ylabel("training loss", color=MUTED, labelpad=-1); ax.legend(loc="upper right", **LEG)

fig.text(0.035, 0.035, "∂L/∂W₂ = hᵀ(p − y)/n,   ∂L/∂W₁ = Xᵀ[(p − y)W₂ᵀ ⊙ 1(z₁ > 0)]/n        digits data, pixels scaled to 0–1  ·  github.com/Priyankagautam08/ml-from-scratch", color=MUTED, fontsize=10)
out = os.path.join(HERE, "day20_backprop.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "backprop"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
