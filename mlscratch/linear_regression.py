"""Linear regression: worked reference implementation.

Model:  y_hat = X w + b
Loss:   L(w, b) = (1 / 2n) * ||X w + b - y||^2 + (l2 / 2) * ||w||^2

Two ways to fit it:

1. Closed form (normal equations). Add a column of ones for the bias, so
   X~ = [1, X] and theta = [b, w]. Setting the gradient to zero gives
       (X~^T X~ + n * l2 * R) theta = X~^T y
   where R is the identity with R[0, 0] = 0 (we do not penalise the bias).
   Solve it with np.linalg.solve (never invert the matrix explicitly).

2. Gradient descent. With residual r = X w + b - y:
       dL/dw = (1/n) X^T r + l2 * w
       dL/db = (1/n) sum(r)
   then w -= lr * dL/dw and b -= lr * dL/db.

See notes/01_linear_regression.md for the full derivation.
"""
import numpy as np


class LinearRegression:
    def __init__(self, method="closed_form", lr=0.1, n_iters=5000, l2=0.0):
        if method not in {"closed_form", "gd"}:
            raise ValueError("method must be 'closed_form' or 'gd'")
        self.method = method
        self.lr = lr
        self.n_iters = n_iters
        self.l2 = l2
        self.w = None
        self.b = 0.0
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape

        if self.method == "closed_form":
            X1 = np.hstack([np.ones((n, 1)), X])          # (n, d + 1)
            reg = n * self.l2 * np.eye(d + 1)
            reg[0, 0] = 0.0                               # no penalty on bias
            theta = np.linalg.solve(X1.T @ X1 + reg, X1.T @ y)
            self.b, self.w = theta[0], theta[1:]
            return self

        self.w = np.zeros(d)
        self.b = 0.0
        self.loss_history = []
        for _ in range(self.n_iters):
            r = X @ self.w + self.b - y                   # residuals, (n,)
            grad_w = X.T @ r / n + self.l2 * self.w
            grad_b = r.mean()
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            self.loss_history.append(0.5 * np.mean(r ** 2)
                                     + 0.5 * self.l2 * self.w @ self.w)
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.w + self.b
