"""Principal component analysis.

1. Centre the data (subtract the column means).
2. Either eigen-decompose the covariance matrix X^T X / (n - 1),
   or take the SVD of the centred X (more stable: X = U S V^T, components = V^T).
3. Keep the top n_components directions; project: Z = (X - mean) V_k.
explained_variance_ratio_ = eigenvalues / sum of all eigenvalues.

Interview checklist: variance maximisation <=> reconstruction error
minimisation, why centre (and often scale), sign ambiguity of components,
choosing the number of components, PCA vs t-SNE/UMAP.
"""
import numpy as np


class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None                # (n_components, n_features)
        self.explained_variance_ratio_ = None  # (n_components,)

    def fit(self, X):
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError

    def fit_transform(self, X):
        return self.fit(X).transform(X)
