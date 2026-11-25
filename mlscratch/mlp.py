"""Two-layer neural network (MLP) for multiclass classification.

Forward:  h = relu(X W1 + b1);  logits = h W2 + b2;  p = softmax(logits)
Loss:     mean cross-entropy
Backward (derive these!):
    dlogits = (p - onehot(y)) / n
    dW2 = h^T dlogits;  db2 = sum(dlogits)
    dh = dlogits W2^T;  dz1 = dh * (z1 > 0)
    dW1 = X^T dz1;      db1 = sum(dz1)
Use He initialisation for W1 and full-batch or mini-batch gradient descent.

Interview checklist: chain rule, vanishing gradients, why softmax + CE gives
(p - y), initialisation, learning rate, overfitting and regularisation.
"""
import numpy as np


class MLPClassifier:
    def __init__(self, hidden=32, lr=0.1, epochs=500, seed=0):
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.seed = seed

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
