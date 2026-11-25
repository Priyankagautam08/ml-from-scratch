"""Generates assets/banner.png and assets/roadmap_30_days.png for the README.

    python assets/make_front_page_figures.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plan import DAYS, PHASES  # noqa: E402

BG, INK, MUTED = "#0F172A", "#F8FAFC", "#94A3B8"
rng = np.random.default_rng(7)


def panel(ax, title, color):
    ax.set_facecolor("#1E293B")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, color=color, fontsize=11, weight="bold", pad=6)


# ----------------------------------------------------------------------------- banner
fig = plt.figure(figsize=(14, 5.6), facecolor=BG)
fig.text(0.04, 0.80, "30 Days of ML Foundations", color=INK, fontsize=38, weight="bold")
fig.text(0.04, 0.70, "End to end, from scratch · 11 algorithms + attention · NumPy only", color="#E9C46A", fontsize=16)
fig.text(0.04, 0.59, "derive the math  →  write the code  →  test against scikit-learn  →  drill against the clock",
         color=MUTED, fontsize=12)

specs = [
    ("Linear reg.", "#E76F51"), ("Logistic reg.", "#E76F51"), ("k-NN", "#E9C46A"),
    ("K-means", "#E9C46A"), ("Decision tree", "#2A9D8F"), ("Boosting", "#2A9D8F"),
    ("SVM", "#457B9D"), ("PCA", "#457B9D"), ("Neural net", "#457B9D"),
]
W, H, y0 = 0.098, 0.36, 0.08
for i, (title, c) in enumerate(specs):
    ax = fig.add_axes([0.04 + i * (W + 0.008), y0, W, H])
    panel(ax, title, c)
    if title == "Linear reg.":
        x = rng.uniform(0, 1, 25); y = 0.2 + 0.6 * x + rng.normal(0, 0.07, 25)
        ax.scatter(x, y, s=10, color=MUTED); ax.plot([0, 1], [0.2, 0.8], color=c, lw=2.5)
    elif title == "Logistic reg.":
        z = np.linspace(-6, 6, 100); ax.plot(z, 1 / (1 + np.exp(-z)), color=c, lw=2.5)
        xs = rng.normal(0, 2.2, 30); ax.scatter(xs, (xs + rng.normal(0, 1, 30) > 0).astype(float), s=10, color=MUTED)
    elif title == "k-NN":
        a = rng.normal([-1, 0], 0.6, (20, 2)); b = rng.normal([1, 0.3], 0.6, (20, 2))
        ax.scatter(*a.T, s=10, color="#E76F51"); ax.scatter(*b.T, s=10, color="#2A9D8F")
        q = np.array([0.1, 0.2]); ax.scatter(*q, s=60, marker="*", color=c, zorder=3)
        ax.add_patch(plt.Circle(q, 0.8, fill=False, color=c, lw=1.5))
    elif title == "K-means":
        for m, cc in zip([[-1, -1], [1.2, -0.6], [0, 1.2]], ["#E76F51", "#2A9D8F", "#457B9D"]):
            p = rng.normal(m, 0.35, (18, 2)); ax.scatter(*p.T, s=10, color=cc)
            ax.scatter(*m, s=70, marker="X", color=c, edgecolor="white", zorder=3)
    elif title == "Decision tree":
        nodes = {0: (0.5, 0.85), 1: (0.25, 0.5), 2: (0.75, 0.5), 3: (0.12, 0.15), 4: (0.38, 0.15), 5: (0.75, 0.15)}
        for p, ch in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5)]:
            ax.plot(*zip(nodes[p], nodes[ch]), color=MUTED, lw=1.5)
        for k, (x, y) in nodes.items():
            ax.scatter(x, y, s=120, color=c if k < 3 else "#E9C46A", zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    elif title == "Boosting":
        m = np.arange(1, 11); ax.bar(m, np.exp(-m / 3), color=c); ax.plot(m, np.exp(-m / 3), "o-", color="#E9C46A", ms=3)
    elif title == "SVM":
        a = rng.normal([-1.2, -0.8], 0.4, (15, 2)); b = rng.normal([1.2, 0.8], 0.4, (15, 2))
        ax.scatter(*a.T, s=10, color="#E76F51"); ax.scatter(*b.T, s=10, color="#2A9D8F")
        xx = np.linspace(-2.4, 2.4, 2)
        for off, ls in [(0, "-"), (0.9, "--"), (-0.9, "--")]:
            ax.plot(xx, -xx + off, color=c, ls=ls, lw=1.8 if off == 0 else 1)
        ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4)
    elif title == "PCA":
        p = rng.multivariate_normal([0, 0], [[1, 0.85], [0.85, 1]], 60); ax.scatter(*p.T, s=8, color=MUTED)
        ax.annotate("", xy=(1.8, 1.8), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5))
        ax.annotate("", xy=(-0.5, 0.5), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#E9C46A", lw=2))
    else:  # neural network
        layers = [3, 4, 2]
        pos = {(l, j): (l, (j - (n - 1) / 2) * 0.8) for l, n in enumerate(layers) for j in range(n)}
        for l in range(len(layers) - 1):
            for j in range(layers[l]):
                for k in range(layers[l + 1]):
                    ax.plot(*zip(pos[(l, j)], pos[(l + 1, k)]), color=MUTED, lw=0.6, alpha=0.7)
        for (l, j), (x, y) in pos.items():
            ax.scatter(x, y, s=90, color=c, zorder=3, edgecolor="white")
        ax.set_xlim(-0.4, 2.4); ax.set_ylim(-1.8, 1.8)
fig.savefig(os.path.join(HERE, "banner.png"), dpi=150, facecolor=BG)
plt.close(fig)

# ----------------------------------------------------------------------------- 30-day roadmap
fig, ax = plt.subplots(figsize=(14, 8.6), facecolor="white")
ax.set_xlim(-0.1, 7); ax.set_ylim(5.75, -1.45); ax.axis("off")
ax.text(0, -1.12, "30 days to strong ML foundations", fontsize=20, weight="bold", color="#0F172A", va="center")
for i, (key, (name, col)) in enumerate(PHASES.items()):
    lx, ly = 0.02 + (i % 3) * 1.6, -0.62 + (i // 3) * 0.3
    ax.add_patch(FancyBboxPatch((lx, ly - 0.09), 0.14, 0.18, boxstyle="round,pad=0.02", fc=col, ec="none"))
    ax.text(lx + 0.2, ly, name, fontsize=10, va="center", color="#334155")
for day, phase, label, _ in DAYS:
    r, c = divmod(day - 1, 7)
    col = PHASES[phase][1]
    ax.add_patch(FancyBboxPatch((c + 0.05, r + 0.05), 0.9, 0.86, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=col, ec="white", lw=2, alpha=0.95))
    txt = "white" if phase in {"tree", "geo", "int", "opt"} else "#1b1b1b"
    ax.text(c + 0.12, r + 0.24, f"Day {day}", fontsize=10, color=txt, weight="bold")
    words, lines, cur = label.split(), [], ""
    for w in words:
        if len(cur + " " + w) > 15 and cur:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    ax.text(c + 0.12, r + 0.5, "\n".join(lines), fontsize=10.5, color=txt, va="top", linespacing=1.15)
for r, name in enumerate(["Week 1", "Week 2", "Week 3", "Week 4", "Final"]):
    ax.text(-0.02, r + 0.5, name, fontsize=9, color="#64748B", rotation=90, va="center", ha="right")
ax.text(2.05, 4.5, "Every day:  15 min math  ·  25 min code (timer)  ·  pytest vs scikit-learn  ·  interview Q&A",
        fontsize=11, color="#334155", va="center")
ax.text(2.05, 4.82, "Every week:  a mini-project with your own implementations  +  timed re-drills of earlier algorithms",
        fontsize=11, color="#334155", va="center")
fig.savefig(os.path.join(HERE, "roadmap_30_days.png"), dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote banner.png and roadmap_30_days.png")
