# 9 · Linear SVM (Day 15)

[← Day 14 · Project 2](project2_tree_ensembles.md) · [Overview](../README.md) · **Next: [Kernels and duality →](09b_kernels.md)**

Two classes, many lines that separate them. Which line is best? The support vector machine (SVM) picks the one with the widest empty street between the classes. Real classes overlap, so it lets some points into the street and charges a price for each. That trade-off is the whole model.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-results) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Linear SVM overview](figures/svm/01_overview.png)

> Code to fill in: [`mlscratch/svm.py`](../mlscratch/svm.py) · Test: `pytest -k svm` · Drill: `python drill.py start svm` · Figure script: [`posts/make_day15_image.py`](../posts/make_day15_image.py)

---

## 1. Intuition

Logistic regression listens to every point, even those far from the boundary. An SVM ignores any point that is safely on the right side. Only the points on the edge of the street, inside it, or on the wrong side shape the line. They are the **support vectors**. In panel 1, 13 of 80 points carry the whole model.

A wide street is a safety buffer. New points land a little away from the training points, and a wide buffer absorbs that.

## 2. Model

Labels are $y \in \{-1, +1\}$. The score is a weighted sum, and the prediction is its sign:

$$f(x) = w^\top x + b, \qquad \hat y = \text{sign}(f(x))$$

The **margin** of a point is $y\,f(x)$. Positive means correct. At least 1 means correct *and* outside the street.

## 3. Objective

$$\min_{w, b}\ \tfrac12 \lVert w \rVert^2 + C \cdot \frac1n \sum_{i=1}^n \max\big(0,\ 1 - y_i (w^\top x_i + b)\big)$$

- First term: a small $\lVert w \rVert$ means a wide street.
- Second term: the **hinge loss**. It is 0 for margin ≥ 1 and grows in a straight line below that.
- $C$ is the price of a violation. Small $C$: wide street, many violations. Large $C$: narrow street, few violations.

This guide averages the hinge loss. scikit-learn **sums** it. So our $C$ equals $n$ times scikit-learn's $C$. Keep that in mind when comparing.

## 4. Derivation

**Why $2 / \lVert w \rVert$ is the street width.** The edges of the street are $f(x) = 1$ and $f(x) = -1$. Start at $x_0$ on the lower edge and walk a distance $d$ along the unit vector $w / \lVert w \rVert$:

$$f\Big(x_0 + d \tfrac{w}{\lVert w \rVert}\Big) = f(x_0) + d \lVert w \rVert = -1 + d \lVert w \rVert$$

This reaches $+1$ when $d = 2 / \lVert w \rVert$. Maximising the width is the same as minimising $\lVert w \rVert$, and $\tfrac12 \lVert w \rVert^2$ is the easier function to work with.

**The subgradient.** The hinge has a corner at margin 1, so there is no derivative there. Any slope between the two sides is valid (a *subgradient*), and we use 0. For a point with margin < 1, the loss is $1 - y_i(w^\top x_i + b)$. Its gradient is $-y_i x_i$ for $w$ and $-y_i$ for $b$. Let $V$ be the set of violating points:

$$g_w = w - \frac{C}{n} \sum_{i \in V} y_i x_i, \qquad g_b = -\frac{C}{n} \sum_{i \in V} y_i$$

**What the optimum says.** Where $g_w = 0$, $w$ is a weighted sum of support vectors only. Day 16 builds on exactly this.

## 5. Training / algorithm

```
w = 0, b = 0
repeat for t = 0, 1, 2, ...:
    V = points with margin < 1
    g_w, g_b = subgradients above
    step = lr / (1 + lr * t)
    w = w - step * g_w;  b = b - step * g_b
    keep the best (w, b) seen so far
```

Two details matter:

- **The step size sets a floor.** With a fixed step, the iterates keep jumping around the corner and stop improving (panel 4). A shrinking step keeps making progress.
- **Keep the best iterate.** A subgradient step can make the objective worse.

## 6. Core Python code

```python
import numpy as np

class LinearSVM:
    def __init__(self, C=1.0, lr=0.01, n_iters=2000):
        self.C, self.lr, self.n_iters = C, lr, n_iters

    def _objective(self, X, s, w, b):
        return 0.5 * w @ w + self.C * np.maximum(0, 1 - s * (X @ w + b)).mean()

    def fit(self, X, y):
        n, p = X.shape
        s = np.where(y == 1, 1.0, -1.0)                 # {0, 1} -> {-1, +1}
        w, b = np.zeros(p), 0.0
        best = (np.inf, w, b)
        for t in range(self.n_iters):
            active = s * (X @ w + b) < 1                # inside the margin, or wrong
            gw = w - self.C * (s[active] @ X[active]) / n
            gb = -self.C * s[active].sum() / n
            step = self.lr / (1 + self.lr * t)          # decays like 1/t
            w, b = w - step * gw, b - step * gb
            obj = self._objective(X, s, w, b)
            if obj < best[0]:                           # a subgradient step can go uphill
                best = (obj, w, b)
        self.objective_, self.w, self.b = best
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
```

## 7. Using scikit-learn

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

fast = make_pipeline(StandardScaler(), LinearSVC(C=1.0))            # many rows
exact = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="linear"))  # plain hinge loss
```

| Class | Loss | Notes |
|---|---|---|
| `LinearSVC` | squared hinge by default | fast on many rows; also penalises the intercept |
| `SVC(kernel="linear")` | hinge | the textbook problem; slow on many rows |
| `SGDClassifier(loss="hinge")` | hinge | one row at a time, for data that does not fit in memory |

These three solve slightly different problems. Small differences in their coefficients are expected.

**Checked against scikit-learn.** The reference is `SVC(kernel="linear")` with $C/n$, on standardised breast-cancer data (426 training rows). "Gap" is how far our objective is above the optimum.

| $C$ | Gap, 2,000 steps | Gap, 20,000 steps | Same test predictions (20,000 steps) |
|---|---|---|---|
| 1 | 0.34% | 0.04% | 100% |
| 10 | 0.01% | 0.001% | 100% |
| 100 | 0.03% | 0.002% | 100% |
| 0.1 | 14.8% | 11.2% | 82.5% |

The last row is a real weakness. With a tiny $C$, the intercept's gradient is tiny too, and the shrinking step never moves $b$ far enough. $w$ is already right (cosine similarity 0.995). A dual solver (Day 16) has no such problem.

## 8. Evaluation: results

**The role of $C$ (panel 3).** Breast-cancer data, 143 test rows.

| $C$ | Street width | Training points inside the street | Train accuracy | Test accuracy |
|---|---|---|---|---|
| 0.3 | 6.74 | 57.0% | 93.9% | 94.4% |
| 1 | 4.78 | 35.7% | 95.1% | 95.8% |
| 10 | 2.17 | 16.0% | 98.4% | 95.1% |
| 100 | 1.06 | 7.0% | 99.1% | 95.8% |
| 1000 | 0.52 | 4.0% | 99.1% | 95.8% |

The street shrinks 13-fold. Test accuracy moves by 1.4 points, which is two patients. Logistic regression also scores 95.8%. On this data, the choice between them does not matter.

**Step size (panel 4, $C = 10$).**

| Step | Gap after 2,000 steps | Gap after 20,000 steps |
|---|---|---|
| fixed 0.1 | 0.25% | 0.25% (stuck) |
| fixed 0.01 | 0.005% | 0.004% (nearly stuck) |
| fixed 0.001 | 0.06% | 0.0003% |
| 0.01 / (1 + 0.01 t) | 0.01% | 0.0005% |

A big fixed step is fast, then stuck. A small one is slow, then precise. The shrinking step gives a good result without choosing between them.

**Scaling.** On the raw columns, the same code scores 87.4%. Standardised, it scores 95.1%. The penalty $\lVert w \rVert^2$ treats all weights alike, so columns must share a scale.

**Metrics.** The output is a score, not a probability. Accuracy, F1 and ROC-AUC all work. For probabilities, calibrate the scores (`CalibratedClassifierCV`) on held-out data.

## 9. Assumptions and diagnostics

- **Roughly linear boundary.** If train and test accuracy are both low, try a kernel or new features.
- **Standardise first**, with the mean and scale of the training rows only.
- **Check the support-vector share.** Most points being support vectors means the classes overlap a lot, or $C$ is too small.
- **Imbalanced classes:** the hinge sum is dominated by the larger class. Use `class_weight="balanced"`.
- **Label noise:** a mislabelled point far inside the wrong class has a large hinge loss. A smaller $C$ limits its pull.

## 10. When is it the right choice?

| Good fit | Poor fit |
|---|---|
| many features, few rows (text, genes) | you need probabilities: use logistic regression |
| a clear margin between classes | many rows with a curved boundary: use trees or a network |
| you want a model set by a few key points | heavy label noise |

## 11. Applications

- **Text classification:** bag-of-words data is wide, sparse and close to linearly separable.
- **Gene-expression studies:** thousands of columns, a few hundred samples.
- **Pedestrian detection:** the classic HOG features plus a linear SVM.
- **On top of embeddings:** a linear SVM on frozen neural-network features is a strong, cheap baseline.

## 12. Complexity

| Step | Cost |
|---|---|
| one subgradient step | $O(np)$ |
| training | $O(npT)$ for $T$ steps |
| prediction | $O(p)$ per row |

**Common bugs:** leaving labels as {0, 1} in the hinge formula; penalising $b$; comparing $C$ values between libraries that sum and average the loss; fitting the scaler on all rows.

## 13. Interview Q&A

**Q1. What does an SVM maximise?**
The width of the street between the classes, $2 / \lVert w \rVert$, minus a penalty for points inside it or on the wrong side.

**Q2. What is a support vector?**
A training point with margin at most 1. Only these affect the solution. Remove any other point, keep the price per violation the same, and the line does not move.

**Q3. Hinge vs logistic loss?**
Hinge is exactly 0 for margin ≥ 1, so easy points are ignored. Logistic loss never reaches 0, so every point keeps a little pull. Logistic regression also gives probabilities.

**Q4. What happens as $C$ grows?**
Violations cost more. The street narrows and fewer points sit inside it. As $C \to \infty$ it becomes the hard-margin SVM, which exists only if the classes are separable.

**Q5. Why a subgradient, not a gradient?**
The hinge has a corner at margin 1. Any slope between the two sides works there.

**Q6. Why does the step size have to shrink?**
Near the optimum the subgradient does not go to zero. With a fixed step the iterates keep jumping around the corner. A shrinking step lets them settle.

**Q7. Is the problem convex?**
Yes. It is a sum of a convex quadratic and convex hinge terms. Any local minimum is global.

**Q8. Why scale the features?**
The penalty treats all weights the same. A column in large units needs a small weight, so it is hardly penalised. Here scaling moved accuracy from 87.4% to 95.1%.

**Q9. How do you handle more than two classes?**
One-vs-rest: one SVM per class, pick the highest score. Or one-vs-one: one SVM per pair, then vote. `SVC` trains one-vs-one, `LinearSVC` one-vs-rest.

**Q10. How do you get probabilities?**
Fit a sigmoid (Platt scaling) or isotonic regression to the scores, on held-out data.

**Q11. Two libraries give different coefficients for the same $C$. Why?**
They may sum or average the loss, use hinge or squared hinge, or penalise the intercept. Compare the objectives first.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 9 | the margin, step by step |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 12 | SVM as hinge loss plus penalty |
| Cortes & Vapnik (1995), *Support-vector networks*, Machine Learning | whole paper | the soft margin |
| Shalev-Shwartz et al. (2007), *Pegasos: Primal Estimated sub-GrAdient SOlver for SVM*, ICML | the algorithm | the shrinking step, with theory |
| scikit-learn user guide: [Support vector machines](https://scikit-learn.org/stable/modules/svm.html) | whole page | which class solves which problem |

---

### What's next

**[Kernels and duality →](09b_kernels.md)** (Day 16) The same model, rewritten so it only needs dot products. Then a straight line can become a curve.
