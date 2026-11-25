"""Random forest classifier = bagging + random feature subsets.

Each tree: train on a bootstrap sample (sample n rows with replacement) and
consider only max_features randomly chosen features at each split
(default sqrt(n_features)). Predict by majority vote across trees.
Reuse your DecisionTreeClassifier from decision_tree.py.

Interview checklist: why averaging de-correlated trees reduces variance,
out-of-bag error, feature importance, RF vs gradient boosting.
"""
import numpy as np

from .decision_tree import DecisionTreeClassifier


class RandomForestClassifier:
    def __init__(self, n_trees=50, max_depth=8, max_features="sqrt", seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.trees = []

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
