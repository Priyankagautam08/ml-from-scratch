# 11b · Backpropagation (Day 20)

[← Day 19 · Forward pass](11_mlp.md) · [Overview](../README.md) · **Next: [Project 3 · Digits →](project3_digits.md)**

Day 19 ran the network forward and got a loss. To learn, the network needs to know how the loss changes when each weight changes. Backpropagation finds all of those slopes in one backward sweep. It is the chain rule, done in an order that never repeats work.

**On this page:** [Intuition](#1-intuition) · [Setup](#2-setup) · [Derivation](#3-derivation) · [Algorithm](#4-the-training-loop) · [Core Python code](#5-core-python-code) · [Gradient checking](#6-gradient-checking) · [PyTorch and scikit-learn](#7-checks-against-pytorch-and-scikit-learn) · [Vanishing gradients](#8-vanishing-gradients) · [Learning rate](#9-learning-rate-batches-and-starting-weights) · [Diagnostics](#10-diagnostics) · [Complexity](#11-complexity) · [Interview Q&A](#12-interview-qa) · [Resources](#13-resources-and-books)

![Backpropagation overview](figures/backprop/01_overview.png)

> Code to fill in: [`mlscratch/mlp.py`](../mlscratch/mlp.py) · Test: `pytest -k mlp` · Drill: `python drill.py start mlp` · Figure script: [`posts/make_day20_image.py`](../posts/make_day20_image.py)

---

## 1. Intuition

A cake is too salty. Trace it back: the batter was salty, because the butter was salty. Each step asks how much of this error came from the step before. Backpropagation does the same, from the loss to the output layer to the hidden layer to the first weights.

The trick is reuse. The error signal at the hidden layer is computed once, then used for every weight below it.

## 2. Setup

The network from [Day 19](11_mlp.md#2-model):

$$z_1 = X W_1 + b_1, \quad h = \max(0, z_1), \quad z_2 = h W_2 + b_2, \quad P = \text{softmax}(z_2), \quad L = -\frac1n \sum_i \log p_{i, y_i}$$

$Y$ is the one-hot matrix: 1 in the correct class, 0 elsewhere.

## 3. Derivation

**Step 1: the output scores.** For one row with correct class $y$:

$$\ell = -\log p_y = -z_y + \log \sum_j e^{z_j} \quad \Rightarrow \quad \frac{\partial \ell}{\partial z_k} = \frac{e^{z_k}}{\sum_j e^{z_j}} - \mathbb{1}(k = y) = p_k - y_k$$

Prediction minus truth, the same as in logistic regression. For the batch:

$$\delta_2 = \frac{\partial L}{\partial z_2} = \frac{P - Y}{n}$$

**Step 2: the output weights.** Since $z_2 = h W_2 + b_2$:

$$\frac{\partial L}{\partial W_2} = h^\top \delta_2, \qquad \frac{\partial L}{\partial b_2} = \sum_i \delta_{2,i}$$

**Step 3: back through $W_2$, then the ReLU.** Each hidden unit collects the error from all the outputs it fed. The ReLU lets it through only where it was active:

$$\delta_1 = \frac{\partial L}{\partial z_1} = \big(\delta_2 W_2^\top\big) \odot \mathbb{1}(z_1 > 0)$$

**Step 4: the first weights.**

$$\frac{\partial L}{\partial W_1} = X^\top \delta_1, \qquad \frac{\partial L}{\partial b_1} = \sum_i \delta_{1,i}$$

**A memory aid.** Every weight gradient is (input to the layer)ᵀ times (error at the layer's output). And every gradient has the same shape as its weight. If the shapes do not fit, the formula is wrong.

## 4. The training loop

```
start weights at random (He)
for each epoch:
    shuffle the rows
    for each batch:
        forward:   z1, h, P
        backward:  d2 = (P - Y)/n;   d1 = (d2 W2^T) * (z1 > 0)
        gradients: W2: h^T d2;       W1: X^T d1
        step:      weight = weight - lr * gradient
```

Compute **all** gradients before changing any weight. Updating $W_2$ first and then using it for $\delta_1$ is a classic silent bug.

## 5. Core Python code

```python
import numpy as np

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)                 # avoids overflow, changes nothing
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

class MLPClassifier:
    def __init__(self, hidden=32, lr=0.1, epochs=500, seed=0, batch_size=None, l2=0.0):
        self.hidden, self.lr, self.epochs, self.seed = hidden, lr, epochs, seed
        self.batch_size, self.l2 = batch_size, l2

    def init_params(self, p, K, rng):
        h = self.hidden
        self.W1 = rng.normal(0, np.sqrt(2 / p), (p, h))  # He initialisation for ReLU
        self.W2 = rng.normal(0, np.sqrt(1 / h), (h, K))
        self.b1, self.b2 = np.zeros(h), np.zeros(K)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        h = np.maximum(0, z1)
        return z1, h, softmax(h @ self.W2 + self.b2)

    def loss(self, X, y):                                # y holds class positions 0..K-1
        p = self.forward(X)[2]
        ce = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()
        return ce + 0.5 * self.l2 * ((self.W1 ** 2).sum() + (self.W2 ** 2).sum())

    def gradients(self, X, y):
        n = len(y)
        z1, h, p = self.forward(X)
        d2 = p.copy()
        d2[np.arange(n), y] -= 1                         # p - onehot(y)
        d2 /= n
        d1 = (d2 @ self.W2.T) * (z1 > 0)                 # back through W2, then the ReLU
        return {"W1": X.T @ d1 + self.l2 * self.W1, "b1": d1.sum(axis=0),
                "W2": h.T @ d2 + self.l2 * self.W2, "b2": d2.sum(axis=0)}

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.classes_, y = np.unique(y, return_inverse=True)
        self.init_params(X.shape[1], len(self.classes_), rng)
        n = len(y); size = self.batch_size or n
        self.history_ = []
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, size):
                i = order[start:start + size]
                for name, g in self.gradients(X[i], y[i]).items():
                    setattr(self, name, getattr(self, name) - self.lr * g)
            self.history_.append(self.loss(X, y))
        return self

    def predict_proba(self, X):
        return self.forward(X)[2]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
```

`l2` adds $\tfrac{\lambda}{2} \lVert W \rVert^2$ to the loss. Its gradient is $\lambda W$. Biases are not penalised.

## 6. Gradient checking

Nudge one weight, rerun the forward pass, and see how the loss moves:

$$\frac{\partial L}{\partial w} \approx \frac{L(w + \varepsilon) - L(w - \varepsilon)}{2 \varepsilon}$$

```python
def gradient_gap(net, X, y, name="W1", eps=1e-5, checks=50, seed=0):
    exact, W = net.gradients(X, y)[name], getattr(net, name)
    rng = np.random.default_rng(seed)
    a, b = [], []
    for _ in range(checks):
        i = tuple(rng.integers(s) for s in W.shape)
        old = W[i]
        W[i] = old + eps; up = net.loss(X, y)
        W[i] = old - eps; down = net.loss(X, y)
        W[i] = old
        a.append((up - down) / (2 * eps)); b.append(exact[i])
    a, b = np.array(a), np.array(b)
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b))
```

**Which $\varepsilon$? (panel 1)** Too small, and rounding noise takes over. Too big, and the step crosses ReLU corners. Here the best central step is about 3e-5, with a gap of 2e-10. The best one-sided step reaches only 9e-8. Use the central version.

**It catches real bugs (panel 2).** Same network, same batch:

| Code | Gap to the numerical gradient |
|---|---|
| correct | 6e-10 |
| ReLU mask forgotten | 0.44 |
| multiplied by `h` instead of `z1 > 0` | 0.41 |
| division by $n$ forgotten | 0.99 |
| wrong sign | 1.00 |

Some of these bugs still train, only worse. The loss goes down, so nothing looks broken. The check is the only honest test.

**Rule of thumb** in 64-bit: below 1e-7 is right, above 1e-3 is a bug, in between deserves a look.

## 7. Checks against PyTorch and scikit-learn

**PyTorch autograd.** Same weights, same digits data, `l2=0.001`: the losses agree to 4e-16 and all four gradients to 1e-16.

**scikit-learn.** Digits, 1,347 training and 450 test rows, 32 hidden units, average of 5 seeds:

| Model | Test accuracy |
|---|---|
| this code, batches of 32, lr 0.1, 60 epochs | 97.2% |
| scikit-learn `MLPClassifier((32,))`, Adam | 97.1% |

## 8. Vanishing gradients

Going back one layer multiplies the signal by that layer's slope. The sigmoid's slope is at most 0.25. Over 20 layers, that shrinks it at every step.

Panel 3 measures the gradient of each layer's weights before training (20 layers of 64 units, 10 random starts):

| Activation | Layer 20 (near the output) | Layer 1 (near the input) |
|---|---|---|
| sigmoid, Xavier start | 0.17 | 3e-13 |
| ReLU, He start | 0.68 | 0.37 |

With sigmoids, the first layer gets a signal about $5 \times 10^{11}$ times weaker than the last. It does not learn. Active ReLUs have slope 1, so the signal survives. Very deep networks also need skip connections and normalisation.

## 9. Learning rate, batches and starting weights

**Learning rate (panel 4).** Full-batch training on digits, 500 epochs, 32 hidden units:

| Learning rate | Final training loss | Test accuracy |
|---|---|---|
| 0.01 | 1.47 | 73.1% (too slow) |
| 0.1 | 0.16 | 96.0% |
| 1 | 0.02 | 97.3% |
| 5 | 2.30 | 10.2% (broken) |

At rate 5, the first steps were so large that all 32 hidden units died. Each now outputs 0 for every training row, so no gradient flows back. The loss sits at $\ln 10$, pure guessing, and never recovers.

**Small batches learn faster per epoch.** After 60 epochs, batches of 32 (lr 0.1) reach a loss of 0.04. Full batches (lr 1) reach 0.16. The small batches made 43 updates per epoch instead of one.

**Equal starting weights fail.** Start every weight at 0.01 and train for 500 epochs. All 32 hidden units stay identical, and accuracy stops at 30.4%. Start at exactly 0 and it stays at 10.2%.

## 10. Diagnostics

- **Overfit 20 rows first.** If the loss does not reach about 0, there is a bug.
- **Loss stuck at $\ln K$:** dead units, a learning rate far too small or too large, or zero starting weights.
- **Loss jumps or becomes `nan`:** lower the learning rate.
- **Train high, validation low:** more data, L2, or early stopping.
- **Run the gradient check once** per new layer type, on a small batch, with dropout off.

## 11. Complexity

| Method | Cost of all gradients |
|---|---|
| backpropagation | a small constant times one forward pass (1.6 times here) |
| nudging every weight | two forward passes **per weight** |

This network has 2,410 parameters. Backprop gets all the slopes about 3,000 times faster than nudging. With a million weights the gap is in the millions. The price is memory: the hidden outputs must be kept for the backward pass.

## 12. Interview Q&A

**Q1. Explain backpropagation in two sentences.**
It applies the chain rule from the loss back to the inputs, one layer at a time. Each layer reuses the error signal from the layer above, so all gradients cost about the same as a forward pass or two.

**Q2. Derive the gradient of softmax plus cross-entropy.**
$\ell = -z_y + \log \sum_j e^{z_j}$. Differentiate by $z_k$: the second term gives $p_k$ and the first gives $-1$ for the correct class. So $p - y$.

**Q3. Is backpropagation the same as gradient descent?**
No. Backprop computes gradients. Gradient descent, or Adam, uses them to update the weights.

**Q4. Why do gradients vanish?**
The backward signal is a product of many slopes and weights. If the typical factor is below 1, it shrinks exponentially with depth.

**Q5. How do you fix vanishing gradients?**
ReLU-type activations, He initialisation, normalisation layers and skip connections. For exploding ones, gradient clipping.

**Q6. How do you test a hand-written gradient?**
Central differences with $\varepsilon \approx 10^{-5}$ in 64-bit, and the relative gap. Below about 1e-7 is right.

**Q7. What is a dead ReLU?**
A unit whose input is negative for every row. Its output and gradient are 0, so it never updates. Large learning rates cause it. Leaky ReLU or a smaller rate helps.

**Q8. ReLU has no derivative at 0. Is that a problem?**
Not in practice. Exact zeros are rare, and any value between 0 and 1 works. Libraries use 0.

**Q9. Why use mini-batches?**
A small sample gives a useful direction at a fraction of the cost, so you take many more steps per epoch. They also suit GPUs.

**Q10. Why does training need more memory than prediction?**
The backward pass needs each layer's input. Checkpointing saves memory by recomputing some of them.

**Q11. How does autograd do this for any network?**
It records each operation in a graph. Every operation knows its own local backward rule. The library then walks the graph backward and applies the chain rule.

## 13. Resources and books

| Resource | Section | Why |
|---|---|---|
| Nielsen, *Neural Networks and Deep Learning*, [Ch. 2](http://neuralnetworksanddeeplearning.com/chap2.html) (free) | whole chapter | the four equations, slowly |
| Stanford CS231n, [backpropagation notes](https://cs231n.github.io/optimization-2/) | whole page | local gradients with small examples |
| Rumelhart, Hinton & Williams (1986), *Learning representations by back-propagating errors*, Nature | whole paper | the classic, four pages long |
| Glorot & Bengio (2010), *Understanding the difficulty of training deep feedforward neural networks*, AISTATS | whole paper | why signals fade with depth |
| Karpathy, [micrograd](https://github.com/karpathy/micrograd) | the code | autograd in about 100 lines |

---

### What's next

**[Project 3 · Digits →](project3_digits.md)** (Day 21) This network, PCA and the SVM meet on handwritten digits.
