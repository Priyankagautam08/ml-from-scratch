"""Gradient boosting for regression with squared loss.

F_0(x) = mean(y)
For m = 1..M:
    residuals r_i = y_i - F_{m-1}(x_i)      (negative gradient of 1/2 (y-F)^2)
    fit a small regression tree h_m to the residuals
    F_m(x) = F_{m-1}(x) + learning_rate * h_m(x)

You need a regression tree (split by largest decrease in squared error,
leaves predict the mean). Write a small one here.

Interview checklist: boosting = gradient descent in function space,
learning rate vs number of trees, why shallow trees, overfitting,
how XGBoost adds second-order terms and regularisation.
"""
import numpy as np


class GradientBoostingRegressor:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
