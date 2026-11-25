"""k-nearest neighbours classifier.

Idea:  store the training data; predict the majority label among the k
       closest training points (Euclidean distance).
Hint:  compute all pairwise distances at once with broadcasting:
       ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
Break ties by choosing the smallest label (this matches the tests).

Interview checklist: O(n*d) per query, curse of dimensionality, why feature
scaling matters, choosing k, KD-trees / approximate nearest neighbours.
"""
import numpy as np


class KNNClassifier:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
