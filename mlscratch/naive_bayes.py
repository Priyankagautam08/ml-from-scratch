"""Gaussian Naive Bayes classifier.

Model:  p(c|x) ∝ p(c) * prod_j N(x_j | mu_cj, var_cj)
Fit:    class priors, per-class feature means and variances
        (add var_smoothing * max feature variance to every variance,
        exactly like scikit-learn, default 1e-9).
Predict: work in log space (sum of log-likelihoods + log prior).

Interview checklist: the "naive" independence assumption, why log space,
zero-variance features, when NB beats logistic regression (small data).
"""
import numpy as np


class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        raise NotImplementedError

    def predict_log_proba(self, X):
        """Normalised log p(c|x), shape (n_samples, n_classes)."""
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
