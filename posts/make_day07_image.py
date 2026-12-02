"""Day 7 post image: Project 1, credit default with four from-scratch models.

    python posts/make_day07_image.py path/to/cs-training.csv
Also writes the same figure to notes/figures/credit_default/01_overview.png.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "projects"))
from credit_default import add1, features, fit_logistic, run_all, sigmoid, split  # noqa: E402

BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"
LEG = dict(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5)
COL = {"linear": D, "logistic": B, "kNN": C, "naive Bayes": A}


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


path = sys.argv[1]
X, Y, _ = features(path); yte = Y[2]
P = run_all(X, Y)

# raw baseline: median fill + standardise, no cleaning
df, y, tr, va, te = split(path)
R = df.fillna(df.loc[tr].median()); Rtr, Rte = R.loc[tr].to_numpy(float), R.loc[te].to_numpy(float)
m, s = Rtr.mean(0), Rtr.std(0)
raw_auc = roc_auc_score(yte, sigmoid(add1((Rte - m) / s) @ fit_logistic((Rtr - m) / s, y[tr].to_numpy())))

fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 7 / 30  ·  Project 1: who will default?", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "150,000 borrowers, 6.7% default. Four models written from scratch: linear, logistic, kNN, naive Bayes.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]
names = list(P)

# 1. accuracy trap
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · The accuracy trap", C)
labels = ["nobody\ndefaults"] + ["linear", "logistic", "kNN", "naive\nBayes"]
acc = [np.mean(yte == 0)] + [np.mean((P[n] >= .5) == yte) for n in names]
rec = [0.0] + [np.mean(P[n][yte == 1] >= .5) for n in names]
x = np.arange(5)
ax.bar(x - 0.2, acc, 0.4, color=MUTED, label="accuracy"); ax.bar(x + 0.2, rec, 0.4, color=A, label="defaults caught")
for i in range(5):
    ax.text(x[i] - 0.2, acc[i] + 0.015, f"{acc[i]:.1%}", color=INK, fontsize=7.5, ha="center", rotation=90, va="bottom")
    ax.text(x[i] + 0.2, rec[i] + 0.015, f"{rec[i]:.0%}", color=A, fontsize=8, ha="center", va="bottom")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5); ax.set_ylim(0, 1.3); ax.set_yticks([0, .25, .5, .75, 1])
ax.text(0.03, 0.955, "threshold 0.5", color=MUTED, fontsize=8.5, transform=ax.transAxes)
ax.legend(loc="upper right", **LEG)
print("acc", np.round(acc, 4), "recall", np.round(rec, 3))

# 2. cleaning beats model choice
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · Cleaning > model choice", B)
lab = ["logistic,\nraw data"] + ["linear", "logistic", "kNN", "naive\nBayes"]
au = [raw_auc] + [roc_auc_score(yte, P[n]) for n in names]
cols = [MUTED] + [COL[n] for n in names]
ax.barh(np.arange(5)[::-1], au, color=cols, height=0.6)
for i, v in enumerate(au):
    ax.text(v + 0.004, 4 - i, f"{v:.3f}", color=INK, fontsize=9.5, va="center")
ax.set_yticks(np.arange(5)[::-1]); ax.set_yticklabels(lab, fontsize=8.5); ax.set_xlim(0.5, 0.95)
ax.set_xlabel("test ROC-AUC", color=MUTED)
ax.text(0.80, 4.0, "cleaned data:\nall four\nwithin 0.01", color=INK, fontsize=9, va="center")
print("auc", np.round(au, 4))

# 3. calibration by decile
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · Same ranking, different odds", D)
for n in ["logistic", "naive Bayes", "linear"]:
    p = P[n]; q = np.quantile(p, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 9)
    mp = [p[b == j].mean() for j in range(10)]; ob = [yte[b == j].mean() for j in range(10)]
    ax.plot(mp, ob, "o-", color=COL[n], lw=2.2, ms=4.5, label=n)
    print(n, "top decile pred", round(mp[-1], 3), "actual", round(ob[-1], 3))
ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
ax.set_xlim(-0.05, 1); ax.set_ylim(-0.02, 0.5)
ax.set_xlabel("predicted default rate (each dot = 10% of borrowers)", color=MUTED, fontsize=8.5)
ax.set_ylabel("actual default rate", color=MUTED, labelpad=2)
ax.text(0.50, 0.38, "top 10%: naive Bayes\nsays 90%, really 34%", color=A, fontsize=9)
ax.legend(loc="lower right", **LEG)

# 4. threshold trade-off for logistic
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Choose the threshold", B)
p = P["logistic"]; ts = np.linspace(0.01, 0.9, 300)
flag = np.array([np.mean(p >= t) for t in ts]); recall = np.array([np.mean(p[yte == 1] >= t) for t in ts])
ax.plot(flag, recall, color=B, lw=2.6, label="logistic regression")
ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="random review")
for t, dx, dy in [(0.5, 0.05, -0.06), (0.1, 0.05, -0.07)]:
    f, r = np.mean(p >= t), np.mean(p[yte == 1] >= t)
    ax.plot(f, r, "o", color=C, ms=7)
    ax.text(f + dx, r + dy, f"threshold {t}: flag {f:.0%},\ncatch {r:.0%} of defaults", color=C, fontsize=8.5)
    print("thr", t, round(f, 3), round(r, 3))
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel("share of borrowers flagged", color=MUTED); ax.set_ylabel("share of defaults caught", color=MUTED, labelpad=2)
ax.legend(loc="lower right", **LEG)

fig.text(0.035, 0.035, "Kaggle 'Give Me Some Credit': 90,000 train / 30,000 validation / 30,000 test  ·  "
         "kNN: k = 501 on 30,000 rows  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10)
out = os.path.join(HERE, "day07_credit_default.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "credit_default"); os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
