# 7 · Random forest (Day 12)

[← Day 11 · Decision trees II](06b_tree_growth.md) · [Overview](../README.md) · **Next: [Gradient boosting →](08_gradient_boosting.md)**

A single deep tree has low bias and high variance: change a few rows and it changes a lot. A random forest grows hundreds of such trees, each on a different bootstrap sample, and makes them different on purpose by letting each split look at only a few random features. Then it averages them. The average keeps the low bias and cancels much of the variance.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation-why-averaging-helps) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-results) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Random forest overview](figures/random_forest/01_overview.png)

> Code to fill in: [`mlscratch/random_forest.py`](../mlscratch/random_forest.py) · Test: `pytest -k random_forest` · Drill: `python drill.py start random_forest` · Figure script: [`posts/make_day12_image.py`](../posts/make_day12_image.py)

---

## 1. Intuition

Ask one expert and you get their quirks. Ask 300 experts who each saw different evidence, and the quirks cancel. That only works if the experts are not all copies of each other.

Two tricks make the trees different:

1. **Bagging** (bootstrap aggregating): each tree trains on $n$ rows drawn **with replacement**.
2. **Random features:** at each split, a tree may only choose among $m$ randomly drawn features, usually $m = \sqrt{d}$ for classification.

## 2. Model

$$\hat p(c \mid x) = \frac{1}{B} \sum_{b=1}^{B} \hat p_b(c \mid x), \qquad \hat y = \arg\max_c \hat p(c \mid x)$$

$\hat p_b$ is the class share in the leaf of tree $b$ that $x$ lands in. scikit-learn averages these probabilities. Breiman's original forest took a majority vote of the trees' classes. The two usually agree.

## 3. Objective

There is no single loss for the forest. Each tree is the Day 11 tree, grown with Gini, usually to full depth with no pruning. The randomness and the averaging do the regularising.

## 4. Derivation: why averaging helps

Let each tree's prediction at $x$ have variance $\sigma^2$, and let any two trees have correlation $\rho$. The average of $B$ trees has variance

$$\operatorname{Var}\Big(\frac{1}{B}\sum_b T_b\Big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$

- More trees shrink the second term toward 0. They never make the forest worse in expectation.
- The first term does not shrink with $B$. Only **lower correlation** $\rho$ reduces it.
- Fewer features per split lowers $\rho$, but also makes each tree weaker (higher $\sigma^2$ and bias). The best $m$ balances the two.

**Out-of-bag rows.** A bootstrap sample of size $n$ misses a given row with probability $(1 - 1/n)^n \approx e^{-1} \approx 0.368$. So each row is unseen by about 37% of the trees. Predicting each row with only those trees gives a validation score for free.

## 5. Training / algorithm

```
for b = 1..B:
    draw n row indices with replacement
    grow a full tree on them; at every split, draw m features and pick the best split among them
    remember which rows were out of bag
predict: average the trees' class shares
OOB score: for each row, average only the trees that did not see it
```

## 6. Core Python code

```python
import numpy as np


def gini(counts):
    p = counts / counts.sum(-1, keepdims=True)
    return 1 - (p ** 2).sum(-1)


def best_split(X, Y, features):
    n = len(X); parent = gini(Y.sum(0)[None])[0]; best = (-np.inf, None, None); nl = np.arange(1, n)
    for j in features:
        order = np.argsort(X[:, j], kind="stable"); xs, Ys = X[order, j], Y[order]
        left = np.cumsum(Ys, 0)[:-1]; right = Ys.sum(0) - left
        gain = parent - (nl * gini(left) + (n - nl) * gini(right)) / n
        gain[xs[1:] == xs[:-1]] = -np.inf
        i = int(np.argmax(gain))
        if gain[i] > best[0] + 1e-12:
            best = (gain[i], j, (xs[i] + xs[i + 1]) / 2)
    return best


class RandomTree:
    """Fully grown Gini tree that looks at max_features random features at every split."""
    def __init__(self, max_features, rng):
        self.max_features, self.rng = max_features, rng

    def fit(self, X, Y):
        self.d = X.shape[1]; self.importance_ = np.zeros(self.d); self.n_ = len(X)
        self.root = self._grow(X, Y); return self

    def _grow(self, X, Y):
        counts = Y.sum(0)
        if (counts > 0).sum() == 1 or len(X) < 2:
            return counts / counts.sum()
        feats = self.rng.choice(self.d, self.max_features, replace=False)
        g, j, t = best_split(X, Y, feats)
        if j is None or not np.isfinite(g) or g <= 0:
            # none of the drawn features can split this node: look at all of them
            # (scikit-learn also inspects more than max_features in this case)
            g, j, t = best_split(X, Y, range(self.d))
            if j is None or not np.isfinite(g) or g <= 0:
                return counts / counts.sum()
        self.importance_[j] += len(X) / self.n_ * g      # weighted impurity decrease (MDI)
        m = X[:, j] <= t
        return (j, t, self._grow(X[m], Y[m]), self._grow(X[~m], Y[~m]))

    def predict_proba(self, X):
        out = []
        for x in X:
            nd = self.root
            while isinstance(nd, tuple):
                j, t, l, r = nd; nd = l if x[j] <= t else r
            out.append(nd)
        return np.array(out)


class RandomForest:
    def __init__(self, n_trees=100, max_features="sqrt", bootstrap=True, seed=0):
        self.n_trees, self.max_features, self.bootstrap, self.seed = n_trees, max_features, bootstrap, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed); n, d = X.shape
        self.classes_ = np.unique(y); Y = (y[:, None] == self.classes_).astype(float)
        m = {"sqrt": max(1, int(np.sqrt(d))), None: d}.get(self.max_features, self.max_features)
        self.trees, oob_sum, oob_cnt = [], np.zeros((n, len(self.classes_))), np.zeros(n)
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, n) if self.bootstrap else np.arange(n)
            t = RandomTree(m, rng).fit(X[idx], Y[idx]); self.trees.append(t)
            out = np.setdiff1d(np.arange(n), idx)                 # rows this tree never saw
            if len(out):
                oob_sum[out] += t.predict_proba(X[out]); oob_cnt[out] += 1
        seen = oob_cnt > 0
        self.oob_score_ = np.mean(self.classes_[oob_sum[seen].argmax(1)] == y[seen])
        imp = np.array([t.importance_ / t.importance_.sum() for t in self.trees])
        self.feature_importances_ = imp.mean(0)
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees], axis=0)   # average the trees' leaf shares

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
```

Each tree is grown with its own random draws, so two forests with different seeds differ slightly. The feature importances here are **MDI** (mean decrease in impurity): each split adds its weighted Gini gain to its feature, and each tree's totals are scaled to sum to 1, as in scikit-learn.

## 7. Using scikit-learn

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", oob_score=True, n_jobs=-1, random_state=0).fit(X_train, y_train)
print(rf.oob_score_, rf.score(X_test, y_test))
perm = permutation_importance(rf, X_test, y_test, n_repeats=20, random_state=0).importances_mean
```

| Parameter | Default | Notes |
|---|---|---|
| `n_estimators` | 100 | more is never worse, only slower; stop when the OOB score flattens |
| `max_features` | `"sqrt"` | the main knob; try 1 to $d$ |
| `max_depth`, `min_samples_leaf` | full trees | rarely need tuning; `min_samples_leaf` of 1–5 |
| `bootstrap` | True | False gives "random subspace" trees on all rows |
| `oob_score` | False | turn on for a free validation score |
| `class_weight` | None | `"balanced_subsample"` for imbalanced classes |

**Checked against scikit-learn.** The two forests use different random numbers, so they cannot match tree by tree. Over 10 random 70/30 splits with 100 trees:

| Data | Test accuracy, this code | scikit-learn | OOB, this code | OOB, scikit-learn |
|---|---|---|---|---|
| breast cancer | 95.6% | 95.8% | 95.7% | 95.9% |
| wine | 98.9% | 98.5% | 97.3% | 97.4% |

The per-split difference had a standard deviation of 0.75 points. The two are equally good.

## 8. Evaluation: results

Synthetic data: 2,000 points, 20 features (6 informative, 6 redundant), 5% of labels random. One 70/30 split unless noted.

**More trees (panel 1).** One full tree: 81.5%. Bagging with all 20 features reached 87.7% at 50 trees and stayed near it. The random forest reached 89.5% at 200 trees and 89.2% at 400. A forest of one tree is worse than a normal tree (79.2%), because it saw only ~63% of the distinct rows.

**Features per split (panel 2).** 200 trees each.

| `max_features` | Correlation between trees | Average single tree | Forest |
|---|---|---|---|
| 1 | 0.22 | 67.6% | 85.8% |
| 2 | 0.33 | 72.2% | 87.3% |
| 4 | 0.43 | 75.8% | **89.5%** |
| 8 | 0.50 | 78.0% | **89.5%** |
| 12 | 0.53 | 78.7% | 88.8% |
| 20 (bagging) | 0.57 | 79.4% | 87.7% |

Correlation is between the trees' predicted probabilities on the test rows. Each tree gets better as $m$ grows, but they also get more alike. The forest is best in between.

**Out-of-bag (panel 3).** 20 random splits, 300 trees. Mean OOB accuracy 89.4%, mean test accuracy 89.6%. The mean absolute gap was 0.9 points, which is about the noise of a 600-row test set.

**Importance can lie (panel 4).** Two informative features with 2 and 3 values, plus two pure-noise features: one continuous, one with 3 values. 10 runs, 300 trees.

| Feature | MDI share | Permutation importance (accuracy drop) |
|---|---|---|
| signal, 2 values | 0.11 | 5.2 points |
| signal, 3 values | 0.09 | 3.5 points |
| noise, continuous | **0.75** | −0.05 points |
| noise, 3 values | 0.05 | 1.0 points |

Impurity importance gave three quarters of the credit to pure noise. A continuous feature offers hundreds of thresholds. Full-depth trees use them to separate single noisy rows, and every one of those splits adds Gini gain. Permutation importance, measured on test rows, gives the noise nothing. This code's own MDI showed the same bias: 0.74 for the continuous noise.

## 9. Assumptions and diagnostics

- **No scaling needed**, as with trees.
- **Use the OOB score** to tune `max_features` and to see when more trees stop helping.
- **Do not trust impurity importance** with mixed feature types. Use permutation importance on held-out data, or SHAP values.
- **Correlated features share importance.** Permuting one of two copies barely hurts, because the forest uses the other. Group them before reading importances.
- **Probabilities are not calibrated.** Averaging pulls them toward the middle. Calibrate if you need them (Day 6).
- **No extrapolation.** Like a tree, a forest predicts flat outside the training range.

## 10. When is it the right choice?

| Good fit | Poor fit |
|---|---|
| a strong default for tabular data with little tuning | top accuracy on tabular data: boosting usually wins (Day 13) |
| mixed feature types, outliers, missing-value imputation not done yet | very high-dimensional sparse data such as text |
| you want a free validation score (OOB) | you need a small, readable model |
| parallel training on many cores | fast, low-memory prediction on a device |

## 11. Applications

- **Credit scoring and fraud** baselines.
- **Bioinformatics:** gene expression classification with many features.
- **Remote sensing:** land-cover classification from pixels.
- **Feature screening** with permutation importance.

## 12. Complexity

| Step | Time |
|---|---|
| training | $O(B \cdot m \cdot n \log^2 n)$ roughly, for full trees with $m$ features tried per split |
| prediction | $O(B \cdot \text{depth})$ per row |
| memory | $O(B \cdot \text{nodes})$; full trees on large data are big |

Trees are independent, so training runs in parallel (`n_jobs=-1`).

## 13. Interview Q&A

**Q1. How does a random forest differ from bagging?**
Bagging trains trees on bootstrap samples. A random forest also restricts each split to $m$ random features, which makes the trees less correlated.

**Q2. Why does averaging reduce variance?**
For $B$ trees with variance $\sigma^2$ and correlation $\rho$, the average has variance $\rho\sigma^2 + (1-\rho)\sigma^2/B$.

**Q3. Can adding trees cause overfitting?**
No. More trees only shrink the $(1-\rho)\sigma^2/B$ term. The forest can still overfit through its trees, but not through their number.

**Q4. What is the out-of-bag score?**
Each row is predicted only by trees whose bootstrap sample missed it, about 37% of them. It works like a validation set.

**Q5. Why $e^{-1}$?**
The chance that a row is never drawn in $n$ draws is $(1-1/n)^n \to e^{-1} \approx 0.368$.

**Q6. How do you choose `max_features`?**
By OOB score or cross-validation. $\sqrt{d}$ is a good start for classification, $d/3$ for regression. Here 4 to 8 of 20 was best.

**Q7. Are forest feature importances reliable?**
Impurity importance is biased toward features with many distinct values. In the test above, pure noise got 75%. Use permutation importance on held-out data.

**Q8. Do forest trees need pruning?**
Usually not. Deep trees have low bias; averaging handles the variance.

**Q9. Random forest or gradient boosting?**
A forest is easier to tune and hard to break. Boosting is usually more accurate after tuning.

**Q10. How does a forest handle imbalanced classes?**
`class_weight="balanced_subsample"`, or balanced bootstrap samples, or adjust the threshold on the averaged probabilities.

**Q11. What are extremely randomized trees?**
Extra-trees draw the threshold at random too, and use all rows. Even less correlation, faster training.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 8.2.1–8.2.2 | bagging, OOB error and random forests |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 15 | the variance formula, OOB, importance |
| Breiman (2001), *Random forests*, Machine Learning | sections 1–4 | the original paper |
| Strobl et al. (2007), *Bias in random forest variable importance measures*, BMC Bioinformatics | results | why impurity importance favours many-valued features |
| scikit-learn example: [Permutation importance vs MDI](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html) | all | the bias, on real data |

---

### What's next

**[Gradient boosting →](08_gradient_boosting.md)** (Day 13) Instead of averaging independent trees, add small trees one at a time, each fixing the last ones' errors.
