"""Linear soft-margin SVM trained with (sub)gradient descent on the primal.

Labels: convert {0, 1} to {-1, +1}.
Loss:   (1/2)||w||^2 + C * mean_i max(0, 1 - y_i (w.x_i + b))
Subgradient: for points with margin < 1 the hinge term contributes
             -C * y_i * x_i (and -C * y_i for b); otherwise 0.

Interview checklist: maximum margin, support vectors, role of C,
hinge vs logistic loss, the dual and the kernel trick (RBF), scaling.
"""
import numpy as np


class LinearSVM:
    def __init__(self, C=1.0, lr=0.01, n_iters=2000):
        self.C = C
        self.lr = lr
        self.n_iters = n_iters
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        raise NotImplementedError

    def decision_function(self, X):
        raise NotImplementedError

    def predict(self, X):
        """Return labels in {0, 1}."""
        raise NotImplementedError
