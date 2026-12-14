# 11 · Neural networks: the forward pass (Day 19)

[← Day 18 · PCA in practice](10b_pca_in_practice.md) · [Overview](../README.md) · **Next: [Backpropagation →](11b_backprop.md)**

A neural network looks mysterious, but it repeats two small steps. Take a weighted sum. Then bend it. One weighted sum is a linear model. Add bends between the sums, and the model can draw any smooth shape. Today covers how a network turns an input into probabilities. Day 20 covers how it learns.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivations](#4-derivations) · [Algorithm](#5-the-forward-pass-step-by-step) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-results) · [Diagnostics](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Forward pass overview](figures/mlp_forward/01_overview.png)

> Code to fill in: [`mlscratch/mlp.py`](../mlscratch/mlp.py) (the forward half today) · Test after Day 20: `pytest -k mlp` · Figure script: [`posts/make_day19_image.py`](../posts/make_day19_image.py)

---

## 1. Intuition

A ReLU unit computes $\max(0, wx + b)$. It is flat, then it rises: one bend. Add a few of them with different weights and you can trace a curve with short straight pieces. In panel 1, 4 units follow the curve roughly (error 0.076). 16 units follow it closely (error 0.004).

Without the bends, stacking layers gains nothing. A weighted sum of weighted sums is still a weighted sum.

## 2. Model

One hidden layer, $K$ classes. For a batch $X$ with $n$ rows and $p$ columns:

$$z_1 = X W_1 + b_1, \qquad h = \max(0, z_1), \qquad z_2 = h W_2 + b_2, \qquad P = \text{softmax}(z_2)$$

| Array | Shape | Digits example |
|---|---|---|
| $X$ | $n \times p$ | 1347 × 64 |
| $W_1$, $b_1$ | $p \times H$, $H$ | 64 × 32, 32 |
| $h$ | $n \times H$ | 1347 × 32 |
| $W_2$, $b_2$ | $H \times K$, $K$ | 32 × 10, 10 |
| $P$ | $n \times K$ | 1347 × 10 |

Parameters: $64 \cdot 32 + 32 + 32 \cdot 10 + 10 = 2{,}410$. Counting them is a common interview warm-up.

## 3. Objective

**Softmax** turns scores (logits) into probabilities:

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

**Cross-entropy** is the average negative log-probability of the correct class:

$$L = -\frac1n \sum_{i=1}^n \log p_{i,\, y_i}$$

With two classes this is the loss from [logistic regression](02_logistic_regression.md).

## 4. Derivations

**Softmax ignores a shift.** Add a constant $c$ to every logit:

$$\frac{e^{z_k + c}}{\sum_j e^{z_j + c}} = \frac{e^c\, e^{z_k}}{e^c \sum_j e^{z_j}} = p_k$$

So subtract the largest logit first. Now every exponent is at most 0 and nothing overflows. Panel 3: with logits near 1000, the plain formula returns `nan`. The shifted one returns the right answer.

**He initialisation.** How large should the starting weights be? Take one unit, $z = \sum_{j=1}^{m} w_j h_j$, with independent zero-mean weights of variance $\sigma^2$:

$$\text{Var}(z) = m\, \sigma^2\, \mathbb{E}[h^2]$$

$z$ is symmetric around 0, and ReLU removes the negative half. So the next layer has $\mathbb{E}[h_{\text{next}}^2] = \tfrac12 \text{Var}(z)$. To keep the size the same from layer to layer:

$$\tfrac12\, m\, \sigma^2 = 1 \quad \Rightarrow \quad \sigma = \sqrt{2 / m}$$

Xavier initialisation, $\sqrt{1/m}$ in this simple form, has no factor 2. It suits tanh, which does not remove half the signal.

**The first loss.** Before training, a 10-class network should be guessing: $p_k \approx 1/10$, so $L \approx \ln 10 = 2.30$.

## 5. The forward pass, step by step

```
z1 = X W1 + b1            weighted sums
h  = max(0, z1)           bend
z2 = h W2 + b2            one score per class
z2 = z2 - max(z2)         per row, for safety
P  = exp(z2) / sum        probabilities
L  = -mean(log P[correct class])
```

## 6. Core Python code

```python
import numpy as np

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)                 # avoids overflow, changes nothing
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

class MLPClassifier:
    def __init__(self, hidden=32, l2=0.0):
        self.hidden, self.l2 = hidden, l2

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

    def predict_proba(self, X):
        return self.forward(X)[2]
```

Try it:

```python
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
net = MLPClassifier(hidden=64)
net.init_params(p=64, K=10, rng=np.random.default_rng(0))
print(net.loss(X / 16, y))                     # close to ln 10 = 2.30
```

## 7. Using scikit-learn

```python
from sklearn.neural_network import MLPClassifier as SkMLP

clf = SkMLP(hidden_layer_sizes=(32,), activation="relu", max_iter=500, random_state=0).fit(X_train, y_train)
W1, W2 = clf.coefs_
b1, b2 = clf.intercepts_
```

**Checked against scikit-learn.** Train scikit-learn's network, copy its four arrays into ours, and compare the probabilities. On iris and on digits the difference is exactly 0.

For real deep learning, use PyTorch or JAX. scikit-learn's version is fine for small tabular problems.

## 8. Evaluation: results

**Starting weights (panel 2).** 256 ReLU units per layer, random inputs of size 1, typical output size (5 seeds):

| Starting standard deviation | After 10 layers | After 30 layers |
|---|---|---|
| 0.01 | 4e-10 | 5e-29 |
| $\sqrt{1/n}$ (Xavier) | 0.032 | 4e-5 |
| $\sqrt{2/n}$ (He) | 1.02 | 1.23 |
| 0.2 | 3,600 | 5e10 |

Xavier loses a factor of $\sqrt2$ at every layer. That adds up to $2^{15} \approx 33{,}000$ over 30 layers.

**The first loss (panel 4).** Digits, 64 hidden units, average of 10 random starts:

| Input | Loss before training |
|---|---|
| pixels scaled to 0–1 | 2.40 |
| raw pixels, 0–16 | 12.3 |
| scaled pixels, output weights 10× larger | 7.9 |

A first loss far above $\ln K$ means the network starts out confidently wrong. It spends its first steps undoing that. The usual causes are unscaled inputs or large output weights. This check takes one line.

## 9. Assumptions and diagnostics

- **Scale the inputs.** Standardise them, or bring them to 0–1.
- **Print the first loss** and compare it with $\ln K$.
- **Print the size of each layer's output.** It should neither shrink to 0 nor explode.
- **Print the shapes.** Most forward-pass bugs are a transposed matrix, or a bias that broadcasts the wrong way.
- **Dead units:** a ReLU unit that outputs 0 for every row gets no gradient. Count them.

## 10. When is it the right choice?

| Good fit | Poor fit |
|---|---|
| images, text, sound | small tables: boosting is often as good and easier |
| lots of data | you must explain each prediction |
| outputs of many kinds, or several tasks at once | very few rows |

## 11. Applications

- **The last layers of most deep models** are exactly this: a small network plus softmax.
- **Transformers** hold a two-layer network inside every block.
- **Recommender systems** put one on top of user and item embeddings.

## 12. Complexity

| Step | Cost |
|---|---|
| forward pass | $O(n\,(pH + HK))$ |
| memory for the outputs | $O(n\,(H + K))$ |
| parameters | $(p + 1) H + (H + 1) K$ |

## 13. Interview Q&A

**Q1. Why does a network need a nonlinearity?**
Without one, $X W_1 W_2 = X W$. Any number of layers collapses into one linear model.

**Q2. Why ReLU rather than sigmoid in hidden layers?**
Its slope is 1 for positive inputs, so gradients do not shrink. The sigmoid's slope is at most 0.25. ReLU is also cheap.

**Q3. Why can't all weights start at zero?**
With ReLU, all-zero weights give zero gradients for the weights, so nothing but the output bias moves. Equal non-zero weights are also bad: every hidden unit computes the same thing and gets the same update forever. Random values break the tie.

**Q4. Where does the 2 in He initialisation come from?**
ReLU removes half of a symmetric signal, so the average square halves. The 2 puts it back.

**Q5. Why subtract the maximum in softmax?**
$e^{1000}$ overflows. Softmax does not change when all logits shift by the same amount, so shift them to at most 0.

**Q6. What should the loss be before training?**
About $\ln K$ for $K$ balanced classes. A much larger value points to unscaled inputs or large output weights.

**Q7. How many parameters does a 784–128–10 network have?**
$784 \cdot 128 + 128 + 128 \cdot 10 + 10 = 101{,}770$.

**Q8. Softmax or sigmoid at the output?**
Softmax when exactly one class is right. One sigmoid per label when several can be right at once.

**Q9. Is softmax output a calibrated probability?**
It sums to 1, but it can be overconfident. Check with a reliability plot. Temperature scaling on validation data often fixes it.

**Q10. Wider or deeper?**
One wide layer can approximate any continuous function on a bounded region. Deep networks can represent some functions with far fewer units. Depth is harder to train, which is why initialisation, normalisation and skip connections matter.

**Q11. Can two networks with different weights be the same function?**
Yes. Reorder the hidden units, along with their rows in $W_2$, and the output is identical.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| Nielsen, *Neural Networks and Deep Learning*, [neuralnetworksanddeeplearning.com](http://neuralnetworksanddeeplearning.com/) (free) | Ch. 1, 4 | the basics, and a visual proof that networks can fit any curve |
| Goodfellow, Bengio & Courville, *Deep Learning*, [deeplearningbook.org](https://www.deeplearningbook.org/) (free) | Ch. 6 | feedforward networks in depth |
| He et al. (2015), [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) | Sec. 2.2 | the $\sqrt{2/n}$ derivation |
| Stanford CS231n [notes](https://cs231n.github.io/) | Neural Networks 1–2 | practical advice on setup |

---

### What's next

**[Backpropagation →](11b_backprop.md)** (Day 20) The same network run backward, so it can learn.
