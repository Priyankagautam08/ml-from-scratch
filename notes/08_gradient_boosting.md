# 8 · Gradient boosting (Day 13)

[← Day 12 · Random forest](07_random_forest.md) · [Overview](../README.md) · **Next: [Linear SVM →](09_svm.md)**

A random forest grows deep trees independently and averages them. Gradient boosting does the opposite: it grows **small** trees **one after another**, and each new tree fits what the current model still gets wrong. Each tree is added with a small weight. After a few hundred steps, many weak trees add up to a strong model.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation-boosting-as-gradient-descent) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-results) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Gradient boosting overview](figures/gradient_boosting/01_overview.png)

> Code to fill in: [`mlscratch/gradient_boosting.py`](../mlscratch/gradient_boosting.py) · Test: `pytest -k gradient_boosting` · Drill: `python drill.py start gradient_boosting` · Figure script: [`posts/make_day13_image.py`](../posts/make_day13_image.py)

---

## 1. Intuition

Predict house prices. Start with the average price. Look at the errors: big houses are under-predicted. Fit a small tree to the errors, and add a tenth of it to the model. Look at the new errors. Fit another small tree. Repeat.

Each tree is weak, often only 4 to 8 leaves. But each one targets the current mistakes. Panel 1 shows this on one feature: after 1 tree the fit is a crude step, after 5 it follows the shape, after 50 it starts chasing noise.

## 2. Model

$$F_M(x) = F_0 + \eta \sum_{m=1}^{M} h_m(x)$$

- $F_0$: a constant (the mean for regression, the log-odds of the base rate for classification).
- $h_m$: a small regression tree.
- $\eta$: the learning rate (shrinkage), usually 0.01 to 0.3.

For binary classification, $F$ is a log-odds score and $P(y = 1 \mid x) = \sigma(F(x))$.

## 3. Objective

Minimise a differentiable loss over the training data:

$$\sum_i L(y_i, F(x_i))$$

| Task | Loss $L(y, F)$ | Negative gradient $-\partial L/\partial F$ |
|---|---|---|
| regression | $\tfrac12 (y - F)^2$ | $y - F$, the residual |
| binary classification | $-[y \log p + (1-y)\log(1-p)]$, $p = \sigma(F)$ | $y - p$ |
| robust regression | absolute or Huber loss | sign of the residual, or a clipped residual |

## 4. Derivation: boosting as gradient descent

Think of the predictions $F = (F(x_1), \dots, F(x_n))$ as the parameters. Gradient descent on the loss would move each one by

$$F(x_i) \leftarrow F(x_i) - \eta\, \frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}$$

But that only changes the training points. To get a function that works on new points, **fit a tree to the negative gradients** $r_i$ and step along the tree instead (Friedman, 2001). For squared error, $r_i = y_i - F(x_i)$: the tree literally fits the residuals.

**Leaf values.** The tree's shape comes from fitting $r_i$ with squared error. Each leaf $R_j$ then gets the value that best lowers the real loss:

- Squared error: the mean residual in the leaf, $\gamma_j = \text{mean}_{i \in R_j}\, r_i$.
- Log loss: one Newton step, $\gamma_j = \dfrac{\sum_{i \in R_j} (y_i - p_i)}{\sum_{i \in R_j} p_i (1 - p_i)}$.

**Why shrink?** A full step ($\eta = 1$) fits the training noise in a few trees. Small steps let many trees share the work, which acts as regularisation.

## 5. Training / algorithm

```
F = F0 for every row
repeat M times:
    r = negative gradient of the loss at F          (residuals for squared error)
    fit a regression tree of depth d to r
    set each leaf's value to the best step for the loss
    F = F + learning_rate * tree(x)
choose M on validation data (early stopping)
```

## 6. Core Python code

```python
import numpy as np


def best_split(X, r, min_leaf=1):
    """Split that most reduces the squared error of residuals r. Returns (gain, feature, threshold)."""
    n = len(r); best = (0.0, None, None); nl = np.arange(1, n); total = r.sum()
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable"); xs, rs = X[order, j], r[order]
        sl = np.cumsum(rs)[:-1]; sr = total - sl
        gain = sl ** 2 / nl + sr ** 2 / (n - nl) - total ** 2 / n          # drop in sum of squared errors
        gain[(xs[1:] == xs[:-1]) | (nl < min_leaf) | (n - nl < min_leaf)] = -np.inf
        i = int(np.argmax(gain))
        if gain[i] > best[0] + 1e-12:
            best = (gain[i], j, (xs[i] + xs[i + 1]) / 2)
    return best


def grow(X, r, depth, max_depth, min_leaf=1):
    """Regression tree on residuals. Leaves store the row indices; values are set afterwards."""
    if depth == max_depth or len(r) < 2 * min_leaf:
        return None
    g, j, t = best_split(X, r, min_leaf)
    if j is None:
        return None
    m = X[:, j] <= t
    return (j, t, grow(X[m], r[m], depth + 1, max_depth, min_leaf), grow(X[~m], r[~m], depth + 1, max_depth, min_leaf))


def leaf_ids(node, X, path=0):
    """Number every leaf by its path; return the leaf id of each row."""
    ids = np.zeros(len(X), dtype=np.int64)
    def go(nd, idx, code):
        if nd is None:
            ids[idx] = code; return
        j, t, l, r = nd; m = X[idx, j] <= t
        go(l, idx[m], 2 * code + 1); go(r, idx[~m], 2 * code + 2)
    go(node, np.arange(len(X)), 0)
    return ids


class GradientBoosting:
    """loss='squared_error' (regression) or 'log_loss' (binary classification, labels 0/1)."""
    def __init__(self, loss="squared_error", n_trees=100, learning_rate=0.1, max_depth=3, min_leaf=1):
        self.loss, self.n_trees, self.lr, self.max_depth, self.min_leaf = loss, n_trees, learning_rate, max_depth, min_leaf

    def fit(self, X, y):
        y = y.astype(float)
        if self.loss == "squared_error":
            self.f0 = y.mean()
        else:
            p = y.mean(); self.f0 = np.log(p / (1 - p))                  # log-odds of the base rate
        F = np.full(len(y), self.f0); self.trees = []
        for _ in range(self.n_trees):
            if self.loss == "squared_error":
                r = y - F                                                # negative gradient of ½(y − F)²
            else:
                p = 1 / (1 + np.exp(-F)); r = y - p                       # negative gradient of the log loss
            tree = grow(X, r, 0, self.max_depth, self.min_leaf)
            ids = leaf_ids(tree, X); values = {}
            for leaf in np.unique(ids):
                m = ids == leaf
                if self.loss == "squared_error":
                    values[leaf] = r[m].mean()                           # best constant for squared error
                else:
                    values[leaf] = r[m].sum() / max((p[m] * (1 - p[m])).sum(), 1e-12)   # one Newton step
            F += self.lr * np.array([values[i] for i in ids])
            self.trees.append((tree, values))
        return self

    def decision_function(self, X, n_trees=None):
        F = np.full(len(X), self.f0)
        for tree, values in self.trees[:n_trees]:
            F += self.lr * np.array([values[i] for i in leaf_ids(tree, X)])
        return F

    def staged(self, X):
        """Yield the prediction after each tree."""
        F = np.full(len(X), self.f0)
        for tree, values in self.trees:
            F = F + self.lr * np.array([values[i] for i in leaf_ids(tree, X)]); yield F

    def predict(self, X):
        F = self.decision_function(X)
        return F if self.loss == "squared_error" else (F > 0).astype(int)

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-self.decision_function(X)))
```

`best_split` uses the identity: for a set with sum $s$ and size $n$, the sum of squared errors around its mean is $\sum r^2 - s^2/n$. So the drop in error from a split is $s_L^2/n_L + s_R^2/n_R - s^2/n$, and only running sums are needed.

## 7. Using scikit-learn

```python
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier

gbr = GradientBoostingRegressor(n_estimators=2000, learning_rate=0.05, max_depth=3,
                                subsample=0.8, n_iter_no_change=50, validation_fraction=0.1, random_state=0).fit(X, y)
print(gbr.n_estimators_)   # trees kept after early stopping

hgb = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=31, early_stopping=True).fit(X, y)
```

| Parameter | Typical | Notes |
|---|---|---|
| `learning_rate` | 0.01–0.1 | smaller needs more trees and usually ends a little better |
| `n_estimators` | hundreds to thousands | choose with early stopping, never by test score |
| `max_depth` | 2–6 | sets how many features can interact in one tree |
| `subsample` | 0.5–0.8 | stochastic gradient boosting: each tree sees a random share of rows |
| `min_samples_leaf` | 5–50 | smooths leaf values |

`HistGradientBoosting*` bins each feature into at most 255 values first. It is much faster on large data and handles missing values. XGBoost, LightGBM and CatBoost follow the same idea with extra regularisation.

**Checked against scikit-learn.** Data rounded to 32-bit floats, as scikit-learn stores it; 200 trees, depth 3, learning rate 0.1.

| Data | Loss | Largest difference on the training rows |
|---|---|---|
| Friedman #1 (500 rows) | squared error | 1e-14 |
| diabetes | squared error | 1e-13 |
| synthetic (800 rows) | log loss | 5e-15 (decision function) |
| breast cancer | log loss | 8e-14 (decision function) |

On **new** points the two can differ when leaves hold one point. Several features can isolate the same single point equally well, and the two codes break that tie differently. The training rows land in the same leaves, but new points between the values may not. With `min_leaf` (scikit-learn: `min_samples_leaf`) of 20 on Friedman #1 and 5 on diabetes, predictions on 2,000 new points were identical.

## 8. Evaluation: results

Friedman #1: $y = 10 \sin(\pi x_1 x_2) + 20(x_3 - \tfrac12)^2 + 10 x_4 + 5 x_5 + \varepsilon$, with 5 extra useless features and noise variance 1. 2,000 points, 50/50 split.

**Learning rate (panel 2).** Depth-3 trees, up to 2,000 of them.

| Learning rate | Best test MSE | At this many trees | Test MSE at 2,000 trees |
|---|---|---|---|
| 1.0 | 4.73 | 10 | 5.85 |
| 0.3 | 2.17 | 132 | 2.23 |
| 0.1 | 1.92 | 421 | 1.96 |
| 0.03 | 1.84 | 1,297 | 1.87 |

Smaller steps need more trees and reach a lower error. Overfitting is slow at small rates: from the best point to 2,000 trees, MSE rose only 0.03 at rate 0.03, but 1.1 at rate 1.0. At rate 0.1 the training MSE at the best point was 0.20, well below the noise variance of 1. The model memorises some noise even at its best.

These "best" points are chosen on the test set to show the curves. To pick the number of trees for real, use validation data, as in panel 4.

**Tree depth (panel 3).** Learning rate 0.1, best over 2,000 trees.

| Depth | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| best test MSE | 3.20 | **1.70** | 1.92 | 1.93 | 2.46 | 3.71 |

A stump (depth 1) uses one feature per tree, so the model is a sum of one-feature functions. It cannot build the $x_1 x_2$ interaction. Depth 2 can, and it was best here. Deeper trees fit noise faster.

**Boosting vs forest (panel 4).** The number of boosting trees was chosen on a validation split taken from the training rows; then the model was refit on all training rows.

| Data | Gradient boosting | Random forest |
|---|---|---|
| Friedman #1, test MSE | **1.95** (751 trees) | 3.78 (500 trees) |
| Day 12 classification data, test accuracy | 87.3% (167 trees) | **89.5%** (200 trees) |

Boosting halved the error on the smooth regression problem. On the noisy classification data the untuned forest won. Boosting is often the best choice on tabular data, but not always, and it needs more tuning.

## 9. Assumptions and diagnostics

- **Always use early stopping** on validation data. Plot validation loss against the number of trees.
- **Tune the learning rate and the number of trees together.** Halve the rate, roughly double the trees.
- **Shallow trees.** Depth 2 to 6. The depth limits how many features interact.
- **Outliers** pull squared-error boosting hard, because later trees chase them. Use Huber or absolute loss.
- **No scaling needed**, as with all trees.
- **Probabilities** from log-loss boosting are usually close to calibrated when early stopping is used. Check with a reliability plot.

## 10. When is it the right choice?

| Good fit | Poor fit |
|---|---|
| tabular data where accuracy matters most | images, audio and text: use neural networks |
| mixed feature types, nonlinear effects, interactions | very small data: a linear model or a forest is safer |
| ranking (LambdaMART) and custom losses | you cannot afford tuning: a forest is more forgiving |
| missing values (histogram versions handle them) | you need to extrapolate beyond the training range |

## 11. Applications

- **Kaggle-style tabular competitions:** XGBoost, LightGBM and CatBoost dominate.
- **Search ranking:** LambdaMART is boosting with a ranking loss.
- **Credit risk and fraud scoring** in production.
- **Click-through prediction** in ads.

## 12. Complexity

| Step | Time |
|---|---|
| one tree of depth $d$ | $O(d \cdot p \cdot n \log n)$ with sorting; $O(d \cdot p \cdot n)$ with histograms |
| $M$ trees | $M$ times that; **sequential**, so it parallelises only inside a tree |
| prediction | $O(M \cdot d)$ per row |

## 13. Interview Q&A

**Q1. How does boosting differ from a random forest?**
A forest averages deep, independent trees to cut variance. Boosting adds shallow trees in sequence, each fixing the last ones' errors, to cut bias.

**Q2. Why "gradient" boosting?**
Each tree fits the negative gradient of the loss with respect to the current predictions. That is gradient descent in function space.

**Q3. What does each tree fit for squared error? For log loss?**
Squared error: the residuals $y - F$. Log loss: $y - p$.

**Q4. What does the learning rate do?**
It shrinks each tree's step. Smaller rates need more trees but generalise better. Here, rate 1.0 bottomed out at MSE 4.73 after 10 trees; rate 0.03 reached 1.84 after 1,297.

**Q5. How do you choose the number of trees?**
Early stopping on a validation set. Never by the test score.

**Q6. Why keep trees shallow?**
Depth sets the order of interactions. Shallow trees are weak learners, which is what boosting wants. Deep trees fit noise fast.

**Q7. Can boosting overfit?**
Yes, with too many trees or too large a learning rate. Unlike a forest, more trees can hurt.

**Q8. How are leaf values set for log loss?**
One Newton step: sum of $(y - p)$ over the leaf, divided by the sum of $p(1-p)$.

**Q9. What is stochastic gradient boosting?**
Each tree is fitted on a random subsample of rows (`subsample < 1`). It adds randomness, lowers variance and speeds training.

**Q10. What does XGBoost add?**
A second-order (Newton) split criterion, L1/L2 penalties on leaf values, a penalty per leaf, column subsampling, and fast histogram and sparse-aware split finding.

**Q11. Boosting or forest on a new tabular problem?**
Start with a forest as a quick baseline. Then tune a boosting model with early stopping. Keep whichever wins on validation data.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 8.2.3 | boosting, the three tuning parameters |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 10.9–10.12 | gradient boosting, shrinkage, interaction depth |
| Friedman (2001), *Greedy function approximation: a gradient boosting machine*, Annals of Statistics | sections 3–4 | the original algorithm; Friedman #1 data |
| Chen & Guestrin (2016), *XGBoost: a scalable tree boosting system*, KDD | sections 2–3 | the regularised objective |
| scikit-learn user guide: [Gradient boosting](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosted-trees) | all | parameters, early stopping, histogram version |

---

### What's next

**[Day 14 · Project 2 and drills](project2_tree_ensembles.md):** one tree, a random forest and gradient boosting on the Day 7 credit data.

**[Linear SVM →](09_svm.md)** (Day 15) Week 3 starts with margins.
