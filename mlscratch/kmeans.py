"""K-means clustering with k-means++ initialisation.

Objective: minimise inertia = sum_i ||x_i - mu_{c(i)}||^2
Lloyd's algorithm: assign each point to the nearest centre, move each centre
to the mean of its points, repeat until centres stop moving (tol) or n_iters.
k-means++: pick the first centre at random, then each next centre with
probability proportional to D(x)^2 (squared distance to nearest chosen centre).

Interview checklist: why it converges (inertia never increases), local optima
and n_init restarts, empty clusters, choosing k (elbow, silhouette),
O(n*k*d) per iteration.
"""
import numpy as np


class KMeans:
    def __init__(self, k=3, n_iters=300, tol=1e-6, n_init=5, seed=0):
        self.k = k
        self.n_iters = n_iters
        self.tol = tol
        self.n_init = n_init
        self.seed = seed
        self.centers_ = None   # (k, n_features)
        self.inertia_ = None   # float

    def fit(self, X):
        raise NotImplementedError

    def predict(self, X):
        """Index of the nearest centre for each row."""
        raise NotImplementedError
