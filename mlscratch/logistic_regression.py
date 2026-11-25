"""Binary logistic regression trained with batch gradient descent.

Model:   p(y=1|x) = sigmoid(w.x + b)
Loss:    mean binary cross-entropy + (l2 / 2) * ||w||^2
Goal:    derive dL/dw and dL/db, then update w and b with gradient descent.

Interview checklist: stable sigmoid, vectorised gradients (no Python loops
over samples), why the loss is convex, what happens with separable data.
"""
import numpy as np


class LogisticRegression:
    def __init__(self, lr=0.1, n_iters=1000, l2=0.0):
        self.lr = lr
        self.n_iters = n_iters
        self.l2 = l2
        self.w = None  # shape (n_features,)
        self.b = 0.0

    def fit(self, X, y):
        """X: (n_samples, n_features), y: (n_samples,) with values in {0, 1}."""
        raise NotImplementedError

    def predict_proba(self, X):
        """Return p(y=1|x) for each row, shape (n_samples,)."""
        raise NotImplementedError

    def predict(self, X, threshold=0.5):
        raise NotImplementedError
