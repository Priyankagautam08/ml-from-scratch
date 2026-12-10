"""Project 2 (Day 14): one tree vs a random forest vs gradient boosting, on the Day 7 credit data.

Data: Kaggle "Give Me Some Credit" (cs-training.csv), the same file and split as Project 1.
It is not in this repo. Download it from https://www.kaggle.com/c/GiveMeSomeCredit/data and run

    python projects/tree_ensembles.py path/to/cs-training.csv

All three models share one tree builder, written in NumPy. It works on binned features
(at most 255 bins per column, like LightGBM and scikit-learn's HistGradientBoosting).
Each row carries a gradient g and a hessian h. A leaf predicts sum(g) / (sum(h) + lam):
- tree and forest: g = y, h = 1, lam = 0, so a leaf predicts the share of defaults.
- boosting: g = y - p, h = p(1 - p), so a leaf takes one Newton step on the log loss.
scikit-learn is used only for the metrics and the checks.
"""
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from credit_default import add1, features, fit_logistic, sigmoid, split


# ---------- binning ----------
def make_bins(Xtr, n_bins=255):
    """Cut points per column from training-row quantiles. Columns with few values keep every value."""
    edges = []
    for x in Xtr.T:
        u = np.unique(x)
        cuts = (u[1:] + u[:-1]) / 2 if len(u) <= n_bins else np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
        edges.append(cuts)
    return edges


def apply_bins(X, edges):
    """Bin code = number of cut points <= x. So 'code <= b' means 'x < cut b'."""
    return np.stack([np.searchsorted(e, x, side="right") for x, e in zip(X.T, edges)], 1).astype(np.int32)


# ---------- one tree builder for all three models ----------
def grow(B, g, h, c=None, max_depth=6, min_leaf=1, lam=0.0, max_features=None, rng=None, n_bins=256):
    """Grow a tree on binned rows B. g, h: per-row gradient and hessian. c: per-row counts for min_leaf.
    Split gain = G_L²/(H_L+lam) + G_R²/(H_R+lam) - G²/(H+lam). Returns arrays and per-feature gain."""
    c = h if c is None else c
    d = B.shape[1]
    feat, thr, left, right, value = [], [], [], [], []
    importance = np.zeros(d)

    def node(idx, depth):
        G, H = g[idx].sum(), h[idx].sum()
        k = len(feat)
        feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
        value.append(G / (H + lam) if H + lam > 0 else 0.0)
        if depth == max_depth or c[idx].sum() < 2 * min_leaf:
            return k
        cols = np.arange(d) if max_features is None else np.sort(rng.choice(d, max_features, replace=False))
        m = len(cols)
        codes = (B[np.ix_(idx, cols)] + np.arange(m) * n_bins).ravel()          # one histogram for all columns
        hist = lambda w: np.bincount(codes, weights=np.repeat(w[idx], m), minlength=m * n_bins).reshape(m, n_bins)
        GL, HL, CL = (np.cumsum(hist(w), 1) for w in (g, h, c))
        GR, HR, CR = G - GL, H - HL, c[idx].sum() - CL
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)
        gain[(CL < min_leaf) | (CR < min_leaf) | (HL <= 0) | (HR <= 0) | ~np.isfinite(gain)] = -np.inf
        j, b = np.unravel_index(int(np.argmax(gain)), gain.shape)
        if not gain[j, b] > 1e-12:
            return k
        f = cols[j]; importance[f] += gain[j, b]
        go = B[idx, f] <= b
        feat[k], thr[k] = f, b
        left[k] = node(idx[go], depth + 1)
        right[k] = node(idx[~go], depth + 1)
        return k

    node(np.flatnonzero(c > 0), 0)
    tree = tuple(np.array(a) for a in (feat, thr, left, right, value))
    return tree, importance


def predict_tree(tree, B):
    """Send every row down the tree at once, one level per loop."""
    feat, thr, left, right, value = tree
    nd = np.zeros(len(B), dtype=np.int64)
    while True:
        i = np.flatnonzero(feat[nd] >= 0)
        if len(i) == 0:
            return value[nd]
        n = nd[i]
        nd[i] = np.where(B[i, feat[n]] <= thr[n], left[n], right[n])


def n_leaves(tree):
    return int((tree[0] < 0).sum())


# ---------- the three models ----------
def fit_tree(B, y, max_depth, min_leaf=1):
    one = np.ones(len(y))
    return grow(B, y.astype(float), one, max_depth=max_depth, min_leaf=min_leaf)[0]


def fit_forest(B, y, n_trees=300, max_features=3, min_leaf=1, max_depth=60, seed=0):
    """Bootstrap counts as row weights. Returns trees, out-of-bag probability per row, and importance."""
    rng = np.random.default_rng(seed); n = len(y); y = y.astype(float)
    trees, imp = [], np.zeros(B.shape[1])
    oob_sum, oob_n = np.zeros(n), np.zeros(n)
    oob_curve = []
    for t in range(n_trees):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)   # how often each row was drawn
        tree, im = grow(B, y * w, w, max_depth=max_depth, min_leaf=min_leaf, max_features=max_features, rng=rng)
        trees.append(tree); imp += im
        out = w == 0                                                        # about 36.8% of rows
        oob_sum[out] += predict_tree(tree, B[out]); oob_n[out] += 1
        if (t + 1) in (1, 2, 5, 10, 20, 50, 100, 200, 300, 500):
            ok = oob_n > 0
            oob_curve.append((t + 1, roc_auc_score(y[ok], oob_sum[ok] / oob_n[ok])))
    return trees, oob_sum / np.maximum(oob_n, 1), imp / imp.sum(), oob_curve


def predict_forest(trees, B):
    return np.mean([predict_tree(t, B) for t in trees], 0)      # average the leaf probabilities


def fit_boosting(B, y, Bva=None, yva=None, n_trees=1000, lr=0.1, max_depth=3, min_leaf=20, lam=0.0):
    """Newton boosting on the log loss. Tracks validation log loss after every tree."""
    y = y.astype(float); p0 = y.mean(); f0 = np.log(p0 / (1 - p0))
    F = np.full(len(y), f0); Fva = None if Bva is None else np.full(len(Bva), f0)
    trees, imp, val_curve = [], np.zeros(B.shape[1]), []
    with np.errstate(over="ignore"):                 # learning rate 1.0 can push F far out; exp overflows harmlessly
        for _ in range(n_trees):
            p = sigmoid(F)
            tree, im = grow(B, y - p, p * (1 - p), c=np.ones(len(y)), max_depth=max_depth, min_leaf=min_leaf, lam=lam)
            trees.append(tree); imp += im
            F += lr * predict_tree(tree, B)
            if Bva is not None:
                Fva += lr * predict_tree(tree, Bva)
                val_curve.append(log_loss(yva, sigmoid(Fva)))
    return (f0, lr, trees), imp / imp.sum(), np.array(val_curve)


def predict_boosting(model, B, n_trees=None):
    f0, lr, trees = model
    return sigmoid(f0 + lr * sum(predict_tree(t, B) for t in trees[:n_trees]))


# ---------- evaluation ----------
def scores(y, p):
    top = np.argsort(-p)[: len(p) // 10]
    return {
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "log-loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "caught in top 10%": y[top].sum() / y.sum(),
    }


def raw_features(path, seed=0):
    """No cleaning: median fill from the training rows, nothing else."""
    df, y, tr, va, te = split(path, seed)
    R = df.fillna(df.loc[tr].median())
    return [R.loc[i].to_numpy(float) for i in (tr, va, te)], [y[i].to_numpy() for i in (tr, va, te)]


def run(path, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    X, Y, names = features(path)
    (ytr, yva, yte) = Y
    edges = make_bins(X[0]); Btr, Bva, Bte = (apply_bins(x, edges) for x in X)
    say(f"train {len(ytr)}, validation {len(yva)}, test {len(yte)}; bins per column: {[len(e) + 1 for e in edges]}")
    R = {"names": names, "Y": Y}

    # 1. one tree: choose depth on validation
    t0 = time.time(); depth_rows = []
    for dpt in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20):
        tr_ = fit_tree(Btr, ytr, dpt)
        depth_rows.append((dpt, n_leaves(tr_), roc_auc_score(ytr, predict_tree(tr_, Btr)), roc_auc_score(yva, predict_tree(tr_, Bva))))
    R["depth"] = depth_rows
    say(pd.DataFrame(depth_rows, columns=["depth", "leaves", "train AUC", "val AUC"]).round(4).to_string(index=False))
    leaf_rows = []
    for ml in (1, 20, 50, 100, 200, 400):
        tr_ = fit_tree(Btr, ytr, 60, ml)
        leaf_rows.append((ml, n_leaves(tr_), roc_auc_score(yva, predict_tree(tr_, Bva))))
    R["min_leaf"] = leaf_rows
    say(pd.DataFrame(leaf_rows, columns=["min_leaf (no depth limit)", "leaves", "val AUC"]).round(4).to_string(index=False))
    best_d = max(depth_rows, key=lambda r: r[3])[0]
    tree = fit_tree(Btr, ytr, best_d); R["tree_depth"] = best_d
    say(f"tree: depth {best_d}, {time.time() - t0:.0f}s")

    # 2. forest: choose min_leaf and max_features on validation (100 trees), then 300 trees
    t0 = time.time(); rf_rows = []
    for mf in (2, 3, 5):
        for ml in (1, 10, 50):
            trees, _, _, _ = fit_forest(Btr, ytr, n_trees=100, max_features=mf, min_leaf=ml)
            rf_rows.append((mf, ml, roc_auc_score(yva, predict_forest(trees, Bva))))
            say(f"  forest max_features={mf} min_leaf={ml}: val AUC {rf_rows[-1][2]:.4f}")
    R["rf_grid"] = rf_rows
    mf, ml, _ = max(rf_rows, key=lambda r: r[2])
    forest, oob, rf_imp, oob_curve = fit_forest(Btr, ytr, n_trees=300, max_features=mf, min_leaf=ml)
    R.update(rf_mf=mf, rf_ml=ml, oob_curve=oob_curve, rf_imp=rf_imp,
             oob_auc=roc_auc_score(ytr, oob), rf_val_auc=roc_auc_score(yva, predict_forest(forest, Bva)))
    R["rf_train_auc"] = roc_auc_score(ytr, predict_forest(forest, Btr))
    say(f"forest: max_features {mf}, min_leaf {ml}, 300 trees; OOB AUC {R['oob_auc']:.4f}, "
        f"val AUC {R['rf_val_auc']:.4f}, train AUC {R['rf_train_auc']:.4f}; {time.time() - t0:.0f}s")

    # 3. boosting: depth and learning rate, tree count by validation log loss
    t0 = time.time(); gb_rows, curves = [], {}
    for dpt, lr in ((1, 0.1), (2, 0.1), (3, 0.1), (5, 0.1), (8, 0.1), (3, 0.3), (3, 1.0)):
        model, imp, curve = fit_boosting(Btr, ytr, Bva, yva, n_trees=800 if lr == 0.1 else 300, lr=lr, max_depth=dpt)
        M = int(np.argmin(curve)) + 1
        auc = roc_auc_score(yva, predict_boosting(model, Bva, M))
        gb_rows.append((dpt, lr, M, curve[M - 1], auc)); curves[(dpt, lr)] = curve
        say(f"  boosting depth {dpt}, lr {lr}: best {M} trees, val log-loss {curve[M - 1]:.4f}, val AUC {auc:.4f}")
    R["gb_grid"], R["gb_curves"] = gb_rows, curves
    dpt, lr, M, _, _ = min(gb_rows, key=lambda r: r[3])
    model, gb_imp, curve = fit_boosting(Btr, ytr, Bva, yva, n_trees=M, lr=lr, max_depth=dpt)
    R.update(gb_depth=dpt, gb_lr=lr, gb_M=M, gb_imp=gb_imp)
    R["gb_train_auc"] = roc_auc_score(ytr, predict_boosting(model, Btr))
    say(f"boosting: depth {dpt}, lr {lr}, {M} trees; {time.time() - t0:.0f}s")

    # 4. test, once
    lg = sigmoid(add1(X[2]) @ fit_logistic(X[0], ytr))
    P = {"logistic (Day 7)": lg, "one tree": predict_tree(tree, Bte),
         "random forest": predict_forest(forest, Bte), "gradient boosting": predict_boosting(model, Bte)}
    R["P"] = P
    say(f"\nTEST: {len(yte)} rows, {int(yte.sum())} defaults")
    say(pd.DataFrame({m: scores(yte, p) for m, p in P.items()}).T.round(4).to_string())

    rng = np.random.default_rng(1); diffs = {m: [] for m in P}
    for _ in range(1000):
        i = rng.integers(0, len(yte), len(yte)); base = roc_auc_score(yte[i], lg[i])
        for m, p in P.items():
            diffs[m].append(roc_auc_score(yte[i], p[i]) - base)
    R["ci"] = {m: np.percentile(v, [2.5, 97.5]) for m, v in diffs.items()}
    say("AUC minus logistic AUC, 95% bootstrap interval:")
    for m, v in R["ci"].items():
        say(f"  {m:18s} {v[0]:+.4f} to {v[1]:+.4f}")

    # 5. raw data: does cleaning still matter for trees?
    XR, YR = raw_features(path); er = make_bins(XR[0]); Br = [apply_bins(x, er) for x in XR]
    m_raw, _, c_raw = fit_boosting(Br[0], YR[0], Br[1], YR[1], n_trees=800, lr=0.1, max_depth=dpt)
    Mr = int(np.argmin(c_raw)) + 1
    mu, sd = XR[0].mean(0), XR[0].std(0)
    with np.errstate(over="ignore"):                   # raw columns reach 3 million; exp overflows harmlessly
        lg_raw = sigmoid(add1((XR[2] - mu) / sd) @ fit_logistic((XR[0] - mu) / sd, YR[0]))
    R["raw"] = {"logistic": roc_auc_score(YR[2], lg_raw),
                "boosting": roc_auc_score(YR[2], predict_boosting(m_raw, Br[2], Mr))}
    say(f"raw data (median fill only): logistic AUC {R['raw']['logistic']:.4f}, boosting AUC {R['raw']['boosting']:.4f} ({Mr} trees)")

    say("importance (share of split gain):")
    say(pd.DataFrame({"forest": rf_imp, "boosting": gb_imp}, index=names).sort_values("boosting", ascending=False).round(3).to_string())
    R.update(Btr=Btr, Bte=Bte, edges=edges)
    return R


if __name__ == "__main__":
    run(sys.argv[1])
