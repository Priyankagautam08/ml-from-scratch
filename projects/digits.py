"""Project 3 (Day 21): PCA + neural network vs SVMs on handwritten digits, all from scratch.

    python projects/digits.py

Data: scikit-learn's load_digits (1,797 images, 8x8 pixels). Nothing to download.
Models: linear SVM (Day 15), RBF SVM (Day 16), PCA (Days 17-18), two-layer network (Days 19-20).
scikit-learn supplies only the data and the split. Takes about two minutes.
"""
import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# ---------- the Week 3 models, copied from the guides ----------
class LinearSVM:
    def __init__(self, C=1.0, lr=0.01, n_iters=2000):
        self.C, self.lr, self.n_iters = C, lr, n_iters

    def _objective(self, X, s, w, b):
        return 0.5 * w @ w + self.C * np.maximum(0, 1 - s * (X @ w + b)).mean()

    def fit(self, X, y):
        n, p = X.shape
        s = np.where(y == 1, 1.0, -1.0)                 # {0, 1} -> {-1, +1}
        w, b = np.zeros(p), 0.0
        best = (np.inf, w, b)
        for t in range(self.n_iters):
            active = s * (X @ w + b) < 1                # inside the margin, or wrong
            gw = w - self.C * (s[active] @ X[active]) / n
            gb = -self.C * s[active].sum() / n
            step = self.lr / (1 + self.lr * t)          # decays like 1/t
            w, b = w - step * gw, b - step * gb
            obj = self._objective(X, s, w, b)
            if obj < best[0]:                           # a subgradient step can go uphill
                best = (obj, w, b)
        self.objective_, self.w, self.b = best
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


def rbf(A, B, gamma):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))

class KernelSVM:
    def __init__(self, C=1.0, gamma=1.0, tol=1e-3, max_iter=100_000):
        self.C, self.gamma, self.tol, self.max_iter = C, gamma, tol, max_iter

    def fit(self, X, y):
        s = np.where(y == 1, 1.0, -1.0)
        K = rbf(X, X, self.gamma)
        a = np.zeros(len(s))
        grad = -np.ones(len(s))                          # gradient of 1/2 a'Qa - sum(a)
        for self.n_iter_ in range(self.max_iter):
            v = -s * grad
            up = np.where(s > 0, a < self.C, a > 0)      # s*a can still go up
            low = np.where(s > 0, a > 0, a < self.C)     # s*a can still go down
            i = np.argmax(np.where(up, v, -np.inf))
            j = np.argmin(np.where(low, v, np.inf))
            if v[i] - v[j] < self.tol:                   # optimal: no pair left to improve
                break
            step = (v[i] - v[j]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            room_i = self.C - a[i] if s[i] > 0 else a[i]
            room_j = a[j] if s[j] > 0 else self.C - a[j]
            step = min(step, room_i, room_j)             # stay inside the box [0, C]
            a[i] = self.C if (step == room_i and s[i] > 0) else 0.0 if step == room_i else a[i] + s[i] * step
            a[j] = 0.0 if (step == room_j and s[j] > 0) else self.C if step == room_j else a[j] - s[j] * step
            grad += s * step * (K[:, i] - K[:, j])
        self.b = (v[i] + v[j]) / 2
        sv = a > 0
        self.support_, self.alpha_ = np.flatnonzero(sv), a[sv]
        self.X_sv, self.coef_ = X[sv], a[sv] * s[sv]     # only support vectors are kept
        return self

    def decision_function(self, X):
        return rbf(X, self.X_sv, self.gamma) @ self.coef_ + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        var = S ** 2 / (len(X) - 1)                      # eigenvalues of the covariance matrix
        big = np.abs(Vt).argmax(axis=1)                  # fix the sign: largest entry positive
        Vt = Vt * np.sign(Vt[np.arange(len(Vt)), big])[:, None]
        k = self.n_components
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = var[:k] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_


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


# ---------- the project ----------
class OneVsRest:
    """One binary SVM per class. Predict the class with the highest score."""
    def __init__(self, make):
        self.make = make

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = [self.make().fit(X, (y == c).astype(int)) for c in self.classes_]
        return self

    def decision_function(self, X):
        return np.column_stack([m.decision_function(X) for m in self.models_])

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]


class WithPCA:
    """Fit PCA on the training rows, then the model on the scores."""
    def __init__(self, k, model):
        self.pca, self.model = PCA(k), model

    def fit(self, X, y):
        self.model.fit(self.pca.fit_transform(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self.pca.transform(X))


def linear(C): return OneVsRest(lambda: LinearSVM(C=C, n_iters=5000))
def rbf_svm(C, gamma): return OneVsRest(lambda: KernelSVM(C=C, gamma=gamma))
def net(hidden, lr, seed=0): return MLPClassifier(hidden, lr, epochs=100, seed=seed, batch_size=32)


KS = (5, 10, 15, 20, 30, 40)
GRIDS = {                                              # simplest settings first: ties go to the first
    "linear SVM": [(linear, (C,)) for C in (100, 1000, 10000)],
    "RBF SVM": [(rbf_svm, (C, g)) for C in (1, 10, 100) for g in (0.03, 0.1, 0.3, 1.0)],
    "network": [(net, (h, lr)) for h in (32, 64, 128) for lr in (0.1, 0.3)],
    "PCA + network": [(lambda k, h, lr: WithPCA(k, net(h, lr)), (k, h, lr)) for k in KS for h in (32, 64) for lr in (0.1, 0.3)],
    "PCA + RBF SVM": [(lambda k, C, g: WithPCA(k, rbf_svm(C, g)), (k, C, g)) for k in KS for C in (1, 10) for g in (0.1, 0.3, 1.0)],
}


def split(y, seed):
    """60 / 20 / 20, same class shares in each part."""
    rest, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    tr, va = train_test_split(rest, test_size=0.25, stratify=y[rest], random_state=seed)
    return tr, va, te


def accuracy(model, X, y):
    return (model.predict(X) == y).mean()


def run(n_splits=10, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    X, y = load_digits(return_X_y=True); X = X / 16
    R = dict(X=X, y=y, test={m: [] for m in GRIDS}, best={m: [] for m in GRIDS}, by_k={"PCA + RBF SVM": [], "PCA + network": []})
    t0 = time.time()
    for seed in range(n_splits):
        tr, va, te = split(y, seed); both = np.r_[tr, va]
        for name, grid in GRIDS.items():
            val = [accuracy(make(*args).fit(X[tr], y[tr]), X[va], y[va]) for make, args in grid]
            make, args = grid[int(np.argmax(val))]                       # chosen on validation rows only
            final = make(*args).fit(X[both], y[both])                    # refit on train + validation
            R["test"][name].append(accuracy(final, X[te], y[te])); R["best"][name].append(args)
            if name in R["by_k"]:
                R["by_k"][name].append([max(v for v, (_, a) in zip(val, grid) if a[0] == k) for k in KS])
            if seed == 0: R.setdefault("first", {})[name] = (final, te)
        say(f"split {seed}: " + ", ".join(f"{m} {R['test'][m][-1]:.3f}" for m in GRIDS) + f"  [{time.time() - t0:.0f}s]")
    say("\nTEST accuracy over", n_splits, "random splits (mean, sd, min, max)")
    for m, v in R["test"].items():
        say(f"  {m:14s} {np.mean(v):.4f}  {np.std(v, ddof=1):.4f}  {min(v):.4f}  {max(v):.4f}   settings {R['best'][m]}")
    ref = np.array(R["test"]["RBF SVM"])
    for m, v in R["test"].items():
        d = ref - np.array(v); say(f"  RBF SVM minus {m:14s} {d.mean():+.4f}; RBF better in {(d > 0).sum()}, equal in {(d == 0).sum()}, worse in {(d < 0).sum()}")

    # random folds vs folds of neighbouring rows (rows next to each other may share a writer)
    fixed = {"linear SVM": lambda: linear(1000), "RBF SVM": lambda: rbf_svm(10, 0.3), "network": lambda: net(64, 0.1)}
    orders = {"neighbours kept together": np.arange(len(y)), "shuffled": np.random.default_rng(0).permutation(len(y))}
    R["folds"] = {m: {} for m in fixed}
    for o, order in orders.items():
        for m, make in fixed.items():
            acc = []
            for te in np.array_split(order, 5):
                tr = np.setdiff1d(np.arange(len(y)), te); acc.append(accuracy(make().fit(X[tr], y[tr]), X[te], y[te]))
            R["folds"][m][o] = acc; say(f"  5 folds, {o:26s} {m:11s} {np.mean(acc):.4f}  {np.round(acc, 3)}")
    say(f"done in {time.time() - t0:.0f}s")
    return R


if __name__ == "__main__":
    R = run()
    best, te = R["first"]["RBF SVM"]
    wrong = te[best.predict(R["X"][te]) != R["y"][te]]
    print("split 0, RBF SVM: wrong", len(wrong), "of", len(te), [(int(R["y"][i]), int(best.predict(R["X"][[i]])[0])) for i in wrong])
    sv = np.unique(np.concatenate([m.support_ for m in best.models_])).size
    print("RBF SVM keeps", sv, "of", len(R["X"]) - len(te), "training images; network weights:", {m: sum(a.size for a in (n.W1, n.b1, n.W2, n.b2)) for m, n in (("network", R["first"]["network"][0]),)})
    for m, (f, te) in R["first"].items():
        t = time.time(); [f.predict(R["X"][te]) for _ in range(20)]; print(f"predict {len(te)} images: {m:14s} {(time.time() - t) / 20 * 1000:.2f} ms")
