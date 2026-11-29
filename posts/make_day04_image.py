"""Day 4 post image: classification metrics (confusion matrix, threshold trade-off, ROC, PR under imbalance).

    python posts/make_day04_image.py
Also writes the same figure to notes/figures/classification_metrics/01_overview.png.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
BG, INK, MUTED, A, B, C, D = "#0F172A", "#F8FAFC", "#94A3B8", "#E76F51", "#2A9D8F", "#E9C46A", "#8AB4F8"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def style(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values(): s.set_color("#334155")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=color, fontsize=12.5, weight="bold", pad=8)


# Day 3's method with malignant = 1. Flipping labels changes the stratified split, so it is a different test set.
X, y = load_breast_cancer(return_X_y=True); y = 1 - y
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
w, b = np.zeros(X.shape[1]), 0.0
for _ in range(1000):
    p = sigmoid(Xtr @ w + b); w -= 0.5 * Xtr.T @ (p - ytr) / len(ytr); b -= 0.5 * np.mean(p - ytr)
p = sigmoid(Xte @ w + b)


def counts(t):
    yhat = p >= t
    return [int(np.sum(m)) for m in ((yte == 1) & yhat, (yte == 0) & yhat, (yte == 1) & ~yhat, (yte == 0) & ~yhat)]


tp, fp, fn, tn = counts(0.5)
prec, rec = tp / (tp + fp), tp / (tp + fn); f1 = 2 * prec * rec / (prec + rec)
auc, ap = roc_auc_score(yte, p), average_precision_score(yte, p)
k = (yte.sum() / 0.02 - yte.sum()) / (yte == 0).sum()          # weight on each benign case -> 2% prevalence
wts = np.where(yte == 1, 1.0, k)
auc2, ap2 = roc_auc_score(yte, p, sample_weight=wts), average_precision_score(yte, p, sample_weight=wts)
prec2 = tp / (tp + k * fp)
print(f"TP {tp} FP {fp} FN {fn} TN {tn} | P {prec:.3f} R {rec:.3f} F1 {f1:.3f} | AUC {auc:.3f} AP {ap:.3f}")
print(f"at 2% prevalence: AUC {auc2:.3f} AP {ap2:.3f} precision@0.5 {prec2:.3f}")

fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
fig.text(0.035, 0.93, "Day 4 / 30  ·  Classification metrics", color=INK, fontsize=26, weight="bold")
fig.text(0.035, 0.875, "Accuracy hides the mistakes that matter. Count them, pick the threshold on purpose, and check PR when positives are rare.",
         color=MUTED, fontsize=13)
W, H, Y0 = 0.205, 0.64, 0.13
xs = [0.035 + i * (W + 0.042) for i in range(4)]

# 1. confusion matrix
ax = fig.add_axes([xs[0], Y0, W, H]); style(ax, "1 · Confusion matrix (t = 0.5)", C)
cells = [[(tp, "TP", B), (fn, "FN\nmissed cancer", A)], [(fp, "FP\nfalse alarm", C), (tn, "TN", "#475569")]]
for r in range(2):
    for c in range(2):
        v, lab, col = cells[r][c]
        ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, color=col, alpha=0.85, ec=BG, lw=3))
        ax.text(c + 0.5, 1 - r + 0.6, str(v), color=INK, fontsize=24, weight="bold", ha="center", va="center")
        ax.text(c + 0.5, 1 - r + 0.27, lab, color=INK, fontsize=9.5, ha="center", va="center")
ax.set_xlim(0, 2); ax.set_ylim(-0.95, 2)
ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["pred. malignant", "pred. benign"], color=MUTED, fontsize=9)
ax.set_yticks([1.5, 0.5]); ax.set_yticklabels(["malignant", "benign"], color=MUTED, fontsize=9, rotation=90, va="center")
ax.text(0.03, -0.18, f"precision = TP/(TP+FP) = {prec:.3f}", color=INK, fontsize=10)
ax.text(0.03, -0.45, f"recall    = TP/(TP+FN) = {rec:.3f}", color=INK, fontsize=10)
ax.text(0.03, -0.72, f"F1 = {f1:.3f}    accuracy = {(tp + tn) / len(yte):.1%}", color=INK, fontsize=10)
ax.tick_params(length=0)

# 2. threshold trade-off
ax = fig.add_axes([xs[1], Y0, W, H]); style(ax, "2 · The threshold is a choice", A)
ts = np.linspace(0.01, 0.99, 197)
P, R, F = [], [], []
for t in ts:
    a, bb, cc, _ = counts(t)
    pr = a / (a + bb) if a + bb else 1.0; rc = a / (a + cc)
    P.append(pr); R.append(rc); F.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
ax.plot(ts, P, color=C, lw=2.4, label="precision"); ax.plot(ts, R, color=B, lw=2.4, label="recall")
ax.plot(ts, F, color=INK, lw=1.8, ls="--", label="F1")
a10 = counts(0.1)
ax.axvline(0.1, color=MUTED, ls=":", lw=1.2); ax.axvline(0.5, color=MUTED, ls=":", lw=1.2)
ax.text(0.085, 0.708, f"t = 0.1: {a10[2]} missed, {a10[1]} false alarms", color=INK, fontsize=8.5, rotation=90, va="bottom", ha="right", bbox=dict(facecolor="#1E293B", edgecolor="none", pad=1.5))
ax.text(0.485, 0.708, f"t = 0.5: {fn} missed, {fp} false alarm", color=INK, fontsize=8.5, rotation=90, va="bottom", ha="right", bbox=dict(facecolor="#1E293B", edgecolor="none", pad=1.5))
ax.set_ylim(0.7, 1.01); ax.set_xlabel("threshold t  (predict malignant if p ≥ t)", color=MUTED); ax.set_ylabel("score", color=MUTED)
ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=9, loc="lower right")

# 3. ROC
ax = fig.add_axes([xs[2], Y0, W, H]); style(ax, "3 · ROC: ranks, not thresholds", B)
fpr, tpr, _ = roc_curve(yte, p)
ax.fill_between(fpr, tpr, color=B, alpha=0.25, step="post"); ax.plot(fpr, tpr, color=B, lw=2.6, drawstyle="steps-post")
ax.plot([0, 1], [0, 1], color="#64748B", ls="--", lw=1); ax.text(0.55, 0.42, "random = 0.5", color=MUTED, fontsize=9, rotation=36)
ax.text(0.3, 0.2, f"ROC-AUC = {auc:.3f}\n= P(random cancer scores\n   above random benign)", color=INK, fontsize=9.5)
ax.set_xlim(-0.02, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel("false positive rate  FP/(FP+TN)", color=MUTED); ax.set_ylabel("true positive rate (recall)", color=MUTED)

# 4. PR under imbalance
ax = fig.add_axes([xs[3], Y0, W, H]); style(ax, "4 · Rare positives: look at PR", D)
pr1, rc1, _ = precision_recall_curve(yte, p)
pr2, rc2, _ = precision_recall_curve(yte, p, sample_weight=wts)
ax.plot(rc1, pr1, color=D, lw=2.4, drawstyle="steps-post", label=f"37% malignant: AP {ap:.3f}")
ax.plot(rc2, pr2, color=A, lw=2.4, drawstyle="steps-post", label=f" 2% malignant: AP {ap2:.3f}")
ax.axhline(0.02, color=A, ls=":", lw=1); ax.text(0.02, 0.04, "baseline = prevalence (0.02)", color=A, fontsize=8.5)
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
ax.set_xlabel("recall", color=MUTED); ax.set_ylabel("precision", color=MUTED)
ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor=INK, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 0.1))
ax.text(0.03, 0.47, f"same model, same scores:\nROC-AUC stays {auc2:.3f}\nprecision at t=0.5: {prec:.2f} → {prec2:.2f}", color=INK, fontsize=9.5)

fig.text(0.035, 0.035, "F1 = 2PR/(P+R)    log-loss scores the probabilities themselves        "
         "Breast-cancer data, test set of 143 tumours (53 malignant)  ·  github.com/Priyankagautam08/ml-from-scratch",
         color=MUTED, fontsize=10.5)
out = os.path.join(HERE, "day04_classification_metrics.png")
fig.savefig(out, dpi=150, facecolor=BG); print(out)
guide = os.path.join(HERE, "..", "notes", "figures", "classification_metrics")
os.makedirs(guide, exist_ok=True)
fig.savefig(os.path.join(guide, "01_overview.png"), dpi=150, facecolor=BG)
