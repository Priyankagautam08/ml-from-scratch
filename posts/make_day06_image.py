"""Day 6 post image: Gaussian Naive Bayes (class Gaussians, log space, overconfidence, learning curve).

    python posts/make_day06_image.py
Also writes the same figure to notes/figures/naive_bayes/01_overview.png.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


X, y = load_breast_cancer(return_X_y=True); y = 1 - y                 # malignant = 1
tr, te, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 6 / 30  ·  Gaussian Naive Bayes", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Fit one bell curve per feature per class, multiply with Bayes' rule, pick the winner. One pass over the data.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. class-conditional Gaussians, weighted by the prior
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · One bell curve per class", C)
f = tr[:, 0]; g = np.linspace(5, 30, 500)
dens = []
for c, col, nm in [(0, B, "benign"), (1, A, "malignant")]:
    v = f[ytr == c]; pri = (ytr == c).mean()
    d = pri * np.exp(-(g - v.mean()) ** 2 / (2 * v.var())) / np.sqrt(2 * np.pi * v.var()); dens.append(d)
    ax.hist(v, bins=np.arange(5, 30, 1), weights=np.full(len(v), 1 / len(f)), color=col, alpha=0.3)
    ax.plot(g, d, color=col, lw=2.4, label=nm)
mid = (g > 10) & (g < 22)
cut = g[mid][np.argmin(np.abs(dens[0] - dens[1])[mid])]; print("boundary", cut)
ax.axvline(cut, ymax=0.93, color=INK, ls="--", lw=1.2); ax.text(cut + 0.5, 0.133, f"equal posterior\nat radius {cut:.1f}", color=INK, fontsize=9)
ax.set_xlabel("mean radius", color=MUTED); ax.text(0.97, 0.955, "curve = P(class) · p(x | class)", color=MUTED, fontsize=8.5, ha="right", transform=ax.transAxes)
ax.legend(loc="center right", **LEG); ax.set_ylim(0, 0.18)

# 2. underflow
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Why log space", A)
d = np.arange(1, 501); prod = np.array([np.prod(np.full(k, 0.1)) for k in d])
dead = int(d[prod == 0][0]); print("product hits zero at", dead)
ok = prod > 0
ax.plot(d, d * np.log10(0.1), color=B, lw=2.6, label="sum of logs (always fine)")
ax.plot(d[ok], np.log10(prod[ok]), color=A, lw=5, alpha=0.6, label="product (log10 of it)")
ax.axvline(dead, ymax=0.93, color=A, ls="--", lw=1.2)
ax.text(dead - 8, -100, f"product becomes\nexactly 0 at\n{dead} features", color=A, fontsize=9.5, ha="right")
ax.set_xlabel("features, each with density 0.1", color=MUTED); ax.text(0.97, 0.955, "y-axis: log10 likelihood", color=MUTED, fontsize=8.5, ha="right", transform=ax.transAxes)
ax.legend(loc="lower left", **LEG)

# 3. duplicated feature -> overconfidence
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Copies of one feature", D)
ks = [1, 2, 3, 5, 10]; ll, au, ex = [], [], []
for k in ks:
    p = GaussianNB().fit(np.repeat(tr[:, [0]], k, 1), ytr).predict_proba(np.repeat(te[:, [0]], k, 1))[:, 1]
    ll.append(log_loss(yte, np.clip(p, 1e-15, 1 - 1e-15))); au.append(roc_auc_score(yte, p)); ex.append(np.mean((p > .99) | (p < .01)))
print("copies", ks, "logloss", np.round(ll, 3), "auc", np.round(au, 3), "extreme", np.round(ex, 3))
ax.plot(ks, ll, "o-", color=A, lw=2.4, label="log-loss"); ax.plot(ks, au, "o-", color=B, lw=2.4, label="ROC-AUC")
ax.plot(ks, ex, "o--", color=D, lw=2, label="share with p < 1% or > 99%")
ax.set_ylim(0, 1.5); ax.set_xticks(ks); ax.set_xlabel("times the same feature is repeated", color=MUTED)
ax.text(1.0, 1.1, "no new information,\nbut far more confident", color=INK, fontsize=9.5)
ax.legend(loc="lower right", **LEG)

# 4. learning curve against logistic regression (100 random subsets per size, fixed test set)
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Fast start, early plateau", B)
ns, nb, lr = [10, 15, 20, 30, 50, 100, 200, 398], [], []
for n in ns:
    a, b = [], []
    for s in range(100):
        r = np.random.default_rng(s)
        ii = np.concatenate([r.permutation(np.where(ytr == c)[0])[:max(2, int(round(n * (ytr == c).mean())))] for c in (0, 1)])
        a.append(GaussianNB().fit(tr[ii], ytr[ii]).score(te, yte))
        b.append(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[ii], ytr[ii]).score(te, yte))
    nb.append(np.mean(a)); lr.append(np.mean(b))
print("NB", np.round(nb, 4), "LR", np.round(lr, 4))
ax.plot(ns, nb, "o-", color=C, lw=2.4, label="Gaussian NB"); ax.plot(ns, lr, "o-", color=D, lw=2.4, label="logistic regression")
ax.set_xscale("log"); ax.set_ylim(0.86, 0.97); ax.set_xlabel("training examples", color=MUTED)
ax.set_ylabel("test accuracy (mean of 100 subsets)", color=MUTED, labelpad=2); ax.legend(loc="lower right", **LEG)

fig.text(0.035, 0.035, "log P(c | x) = log P(c) + Σ log N(xⱼ; μ, σ²) + const        "
         "Breast-cancer data: 398 train / 171 test tumours, 30 features  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day06_naive_bayes.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "naive_bayes"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
