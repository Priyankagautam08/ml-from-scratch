"""CART decision tree classifier (binary splits on numeric features).

Split criterion: Gini impurity  G = 1 - sum_c p_c^2   (or entropy).
At each node, try every feature and every threshold (midpoints between
sorted unique values) and keep the split with the largest impurity decrease.
Stop when max_depth is reached, the node is pure, or it has fewer than
min_samples_split samples. Leaves predict the majority class.

Interview checklist: greedy vs optimal trees, overfitting and pruning,
O(n log n * d) per level with sorting, Gini vs entropy, feature importance.
"""
import numpy as np


class DecisionTreeClassifier:
    def __init__(self, max_depth=5, min_samples_split=2, criterion="gini",
                 max_features=None, seed=0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.max_features = max_features  # used by RandomForest (None = all)
        self.seed = seed
        self.root = None

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
