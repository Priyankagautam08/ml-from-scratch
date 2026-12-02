"""Project 1 (Day 7): credit default with four from-scratch models.

Data: Kaggle "Give Me Some Credit" (cs-training.csv). It is not in this repo.
Download it from https://www.kaggle.com/c/GiveMeSomeCredit/data and run

    python projects/credit_default.py path/to/cs-training.csv

Only NumPy is used for the models. pandas loads the CSV. scikit-learn is used
for the split and the metrics, and to check each model's predictions.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

LATE = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]
LOGGED = ["MonthlyIncome", "DebtRatio", "NumberOfOpenCreditLinesAndLoans", "NumberRealEstateLoansOrLines"] + LATE


# ---------- data ----------
def split(path, seed=0):
    """60 / 20 / 20 train / validation / test, stratified on the label."""
    df = pd.read_csv(path, index_col=0)
    y = df.pop("SeriousDlqin2yrs")
    tr, te = train_test_split(df.index, test_size=0.2, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
    return df, y, tr, va, te


def clean(d, fill=None):
    """Turn broken values into missing values plus a flag, log the skewed columns, fill with train medians."""
    d = d.copy()
    code = (d[LATE] >= 96).any(axis=1)                 # 96 / 98 are codes, not counts
    d.loc[code, LATE] = 0
    inc_na = d.MonthlyIncome.isna()
    d.loc[inc_na, "DebtRatio"] = np.nan                # without income, "DebtRatio" is debt in dollars
    util_bad = d.RevolvingUtilizationOfUnsecuredLines > 2
    d.loc[util_bad, "RevolvingUtilizationOfUnsecuredLines"] = np.nan
    d.loc[d.age == 0, "age"] = np.nan
    d["NumberOfDependents"] = d.NumberOfDependents.fillna(0)
    d[LOGGED] = np.log1p(d[LOGGED])
    if fill is not None:
        d = d.fillna(fill)
    d["late_code"] = code.astype(float)
    d["income_missing"] = inc_na.astype(float)
    d["util_over_2"] = util_bad.astype(float)
    return d


def features(path, seed=0):
    df, y, tr, va, te = split(path, seed)
    fill = clean(df.loc[tr]).median()                  # medians from the training rows only
    X = [clean(df.loc[i], fill).to_numpy(float) for i in (tr, va, te)]
    mu, sd = X[0].mean(0), X[0].std(0)
    X = [(x - mu) / sd for x in X]
    Y = [y[i].to_numpy() for i in (tr, va, te)]
    return X, Y, list(clean(df.loc[tr[:5]]).columns)


# ---------- the four models ----------
def add1(X):
    return np.c_[np.ones(len(X)), X]


def fit_linear(X, y):
    return np.linalg.lstsq(add1(X), y, rcond=None)[0]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_logistic(X, y, lam=1e-4, iters=25):
    """Newton's method on the mean cross-entropy plus (lam/2)·||w||², intercept not penalised."""
    A = add1(X); n, d = A.shape; w = np.zeros(d)
    R = lam * np.diag(np.r_[0, np.ones(d - 1)])
    for _ in range(iters):
        p = sigmoid(A @ w)
        g = A.T @ (p - y) / n + R @ w
        H = (A * (p * (1 - p))[:, None]).T @ A / n + R
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def knn_proba(Xfit, yfit, X, k, chunk=2000):
    """Share of defaults among the k nearest training rows. Works in chunks to save memory."""
    out = np.empty(len(X)); sq = (Xfit ** 2).sum(1)
    for s in range(0, len(X), chunk):
        D = sq[None, :] - 2 * X[s:s + chunk] @ Xfit.T  # ||a||² is the same for every column, so it is dropped
        idx = np.argpartition(D, k, axis=1)[:, :k]
        out[s:s + chunk] = yfit[idx].mean(1)
    return out


def fit_gnb(X, y, eps=1e-9):
    cls = np.unique(y)
    var = np.array([X[y == c].var(0) for c in cls]) + eps * X.var(0).max()
    return (np.log([(y == c).mean() for c in cls]), np.array([X[y == c].mean(0) for c in cls]), var)


def gnb_proba(model, X):
    logp, mu, var = model
    J = logp - 0.5 * np.log(2 * np.pi * var).sum(1) - 0.5 * (((X[:, None, :] - mu) ** 2) / var).sum(2)
    J -= J.max(1, keepdims=True); P = np.exp(J)
    return (P / P.sum(1, keepdims=True))[:, 1]


def run_all(X, Y, k=501, knn_rows=30000, seed=0):
    (Xtr, Xva, Xte), (ytr, yva, yte) = X, Y
    sub = np.random.default_rng(seed).choice(len(Xtr), knn_rows, replace=False)
    return {
        "linear": add1(Xte) @ fit_linear(Xtr, ytr),
        "logistic": sigmoid(add1(Xte) @ fit_logistic(Xtr, ytr)),
        "kNN": knn_proba(Xtr[sub], ytr[sub], Xte, k),
        "naive Bayes": gnb_proba(fit_gnb(Xtr, ytr), Xte),
    }


# ---------- evaluation ----------
def scores(y, p):
    top = np.argsort(-p)[: len(p) // 10]
    return {
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, np.clip(p, 0, 1)),
        "log-loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "accuracy@0.5": np.mean((p >= 0.5) == y),
        "recall@0.5": np.mean(p[y == 1] >= 0.5),
        "caught in top 10%": y[top].sum() / y.sum(),
    }


if __name__ == "__main__":
    X, Y, names = features(sys.argv[1])
    yte = Y[2]
    print(f"test rows {len(yte)}, default rate {yte.mean():.3f}, accuracy of 'nobody defaults' {np.mean(yte == 0):.4f}")
    print(pd.DataFrame({m: scores(yte, p) for m, p in run_all(X, Y).items()}).T.round(4).to_string())
