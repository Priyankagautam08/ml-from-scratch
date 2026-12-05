# 6b · Decision tree (CART), part II: growing, stopping and pruning (Day 11)

[← Day 10 · Decision trees I: the best split](06_decision_tree.md) · [Overview](../README.md) · **Next: [Random forest →](07_random_forest.md)**

Day 10 picked one split. Today the tree repeats that inside every child until something tells it to stop. Left alone, it stops only when every leaf is pure. Then it has learned the training set by heart, noise included. This page covers the rules that stop it earlier, and pruning, which grows it fully and then cuts it back.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Pruning derivation](#4-derivation-cost-complexity-pruning) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Results](#8-evaluation-results) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Decision trees II overview](figures/decision_tree_growth/01_overview.png)

> Code to fill in: [`mlscratch/decision_tree.py`](../mlscratch/decision_tree.py) · Test: `pytest -k decision_tree` · Drill: `python drill.py start decision_tree` · Figure script: [`posts/make_day11_image.py`](../posts/make_day11_image.py)

---

## 1. Intuition

Every split makes the training error smaller or leaves it the same. So a tree can always reach 100% training accuracy, as long as no two identical points have different labels. That is the problem: the last splits separate single noisy points. They are rules about noise.

Two fixes:

- **Stop early (pre-pruning):** do not split a node that is too deep, too small, or gains too little.
- **Prune afterwards (post-pruning):** grow the full tree, then remove the branches that add the least for their size.

## 2. Model

The tree is the Day 10 tree, grown by recursion. A node becomes a leaf when any stopping rule fires:

| Rule | scikit-learn name | Stops when |
|---|---|---|
| depth | `max_depth` | the node is at that depth |
| node size | `min_samples_split` | the node has fewer points |
| leaf size | `min_samples_leaf` | no split leaves at least this many points on each side |
| gain | `min_impurity_decrease` | the best split's weighted gain $\frac{n_t}{n}\,\Delta I$ is too small |
| purity | always | all points in the node have one class |

## 3. Objective

**Cost-complexity** (Breiman et al., 1984). For a tree $T$ with leaves $\tilde T$:

$$R_\alpha(T) = R(T) + \alpha\, |\tilde T|$$

$R(T)$ is the training risk: the sum over leaves of (share of points in the leaf) × (its impurity). scikit-learn uses Gini impurity here; the original CART used the misclassification rate. $\alpha \ge 0$ is the price of one more leaf. $\alpha = 0$ keeps the full tree. A large $\alpha$ leaves only the root.

## 4. Derivation: cost-complexity pruning

Take an internal node $t$ with subtree $T_t$. Keeping the subtree costs $R(T_t) + \alpha |\tilde T_t|$. Cutting it to a single leaf costs $R(t) + \alpha$. They are equal when

$$\alpha = g(t) = \frac{R(t) - R(T_t)}{|\tilde T_t| - 1}$$

$g(t)$ is the training risk the subtree saves **per extra leaf**. The node with the smallest $g(t)$ is the **weakest link**: it is the first one worth cutting as $\alpha$ grows.

**Weakest-link pruning:**

1. Start with the full tree, $\alpha_0 = 0$.
2. Find the internal node with the smallest $g(t)$. Cut it. Record $\alpha_{k+1} = g(t)$.
3. Repeat until only the root is left.

This gives a short sequence of nested trees, one for each range of $\alpha$. Breiman et al. proved that each one is the best subtree for its $\alpha$. Choose $\alpha$ by cross-validation.

## 5. Training / algorithm

```
grow(node, depth):
    if a stopping rule fires: return a leaf with the class counts
    find the best split (Day 10), keeping at least min_samples_leaf points per side
    if its weighted gain < min_impurity_decrease: return a leaf
    split the points; grow(left, depth + 1); grow(right, depth + 1)

prune(tree, alpha):
    while the weakest link has g(t) <= alpha: turn it into a leaf
```

To choose $\alpha$: get the path of $\alpha$ values from the full tree, then pick the one with the best cross-validated accuracy.

## 6. Core Python code

```python
import numpy as np


def gini(counts):
    p = counts / counts.sum(-1, keepdims=True)
    return 1 - (p ** 2).sum(-1)


def best_split(X, Y, min_leaf=1):
    """Best (gain, feature, threshold) with at least min_leaf points on each side."""
    n = len(X); parent = gini(Y.sum(0)[None])[0]; best = (-np.inf, None, None); nl = np.arange(1, n)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable"); xs, Ys = X[order, j], Y[order]
        left = np.cumsum(Ys, 0)[:-1]; right = Ys.sum(0) - left
        gain = parent - (nl * gini(left) + (n - nl) * gini(right)) / n
        gain[(xs[1:] == xs[:-1]) | (nl < min_leaf) | (n - nl < min_leaf)] = -np.inf
        i = int(np.argmax(gain))
        if gain[i] > best[0] + 1e-12:
            best = (gain[i], j, (xs[i] + xs[i + 1]) / 2)
    return best


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, min_impurity_decrease=0.0):
        self.max_depth, self.min_split = max_depth, min_samples_split
        self.min_leaf, self.min_dec = min_samples_leaf, min_impurity_decrease

    def fit(self, X, y):
        self.classes_ = np.unique(y); Y = (y[:, None] == self.classes_).astype(float)
        self.n_ = len(X); self.root = self._grow(X, Y, 0)
        return self

    def _grow(self, X, Y, depth):
        counts = Y.sum(0); n = len(X); leaf = {"counts": counts}
        if ((self.max_depth is not None and depth >= self.max_depth) or n < self.min_split
                or n < 2 * self.min_leaf or (counts > 0).sum() == 1):           # stopping rules
            return leaf
        g, j, t = best_split(X, Y, self.min_leaf)
        if j is None or not np.isfinite(g) or n / self.n_ * g < self.min_dec:  # weighted decrease, as scikit-learn
            return leaf
        m = X[:, j] <= t
        return {"counts": counts, "feature": j, "threshold": t,
                "left": self._grow(X[m], Y[m], depth + 1), "right": self._grow(X[~m], Y[~m], depth + 1)}

    def predict(self, X):
        out = []
        for x in X:
            nd = self.root
            while "feature" in nd:
                nd = nd["left"] if x[nd["feature"]] <= nd["threshold"] else nd["right"]
            out.append(nd["counts"].argmax())
        return self.classes_[np.array(out)]


def _risk(nd, n):                       # R(t): the node's Gini if it were a leaf, weighted by its share of points
    c = nd["counts"]; return c.sum() / n * gini(c[None])[0]


def _subtree(nd, n):                    # (R of the subtree's leaves, number of leaves)
    if "feature" not in nd:
        return _risk(nd, n), 1
    a, b = _subtree(nd["left"], n), _subtree(nd["right"], n)
    return a[0] + b[0], a[1] + b[1]


def weakest_link(tree):
    """Internal node with the smallest g(t) = (R(t) − R(T_t)) / (|leaves(T_t)| − 1)."""
    best, node, stack = np.inf, None, [tree.root]
    while stack:
        nd = stack.pop()
        if "feature" in nd:
            r, L = _subtree(nd, tree.n_); g = (_risk(nd, tree.n_) - r) / (L - 1)
            if g < best - 1e-15:
                best, node = g, nd
            stack += [nd["left"], nd["right"]]
    return best, node


def prune(tree, alpha):
    """Cost-complexity pruning: cut weakest links while g(t) <= alpha. Changes the tree in place."""
    while "feature" in tree.root:
        g, node = weakest_link(tree)
        if g > alpha:
            break
        for k in ("feature", "threshold", "left", "right"):
            node.pop(k)
    return tree


def prune_path(tree):
    """All alphas at which the pruned tree changes (scikit-learn's ccp_alphas). Prunes the tree to its root."""
    alphas = [0.0]
    while "feature" in tree.root:
        g, node = weakest_link(tree)
        for k in ("feature", "threshold", "left", "right"):
            node.pop(k)
        alphas.append(max(g, alphas[-1]))
    return np.array(alphas)
```

Each node keeps its class `counts`, so pruning only has to delete the children. `prune_path` changes the tree it is given; pass a copy (`copy.deepcopy`) if you want to keep the full tree.

## 7. Using scikit-learn

```python
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

alphas = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_train, y_train).ccp_alphas
search = GridSearchCV(DecisionTreeClassifier(random_state=0), {"ccp_alpha": alphas[:-1]}, cv=5).fit(X_train, y_train)
tree = search.best_estimator_
print(tree.get_n_leaves(), tree.get_depth(), tree.score(X_test, y_test))
```

`alphas[:-1]` drops the last value, which prunes the tree to its root.

**Checked against scikit-learn.**

- **Splits.** 10 synthetic data sets × 5 settings (none, `max_depth=3`, `min_samples_leaf=5`, `min_samples_split=20`, `min_impurity_decrease=0.005`). At all 1,247 internal nodes of scikit-learn's trees, `best_split` on that node's points found the same gain, to about 3e-16.
- **Whole trees.** Deep in a tree, nodes hold only a few points. There, several features often split them equally well. Those exact ties break differently in the two codes, so fully grown trees often differ in a few deep branches. Leaf counts matched in 86% of the 50 fits.
- **Pruning.** On 30 data sets, the $\alpha$ path matched scikit-learn's exactly in 21. In the other 9, the full trees already differed because of a tie. Pruned to the 90th-percentile $\alpha$, all 30 trees gave identical predictions on 5,000 test points. The ties sit in the branches that pruning removes.

scikit-learn stores features as 32-bit floats. To compare exactly, round your data with `X.astype(np.float32).astype(np.float64)` first.

## 8. Evaluation: results

Synthetic data: 1,500 points, 10 features (5 informative), 10% of labels assigned at random (`flip_y=0.1`). 70/30 splits; means over 20 splits.

**Depth (panel 1).** Training accuracy climbs to 99.8% at depth 15. Test accuracy peaks at 82.3% at depth 6, then falls to 78.2%.

**Label noise (panel 2).** 10 splits per noise level. More noise, bigger full tree. The pruned tree gets smaller, because there is less real signal to describe.

| Labels assigned at random | Leaves, full tree | Leaves, pruned | Test accuracy, full | Test accuracy, pruned |
|---|---|---|---|---|
| 0% | 81 | 29 | 86.9% | 87.8% |
| 10% | 130 | 21 | 78.3% | 82.2% |
| 20% | 165 | 12 | 71.4% | 77.8% |
| 30% | 192 | 9 | 67.0% | 74.4% |

**Four ways to stop (panel 4).** Each setting chosen by 5-fold CV on the training rows.

| Rule | Test accuracy (mean ± sd) | Leaves |
|---|---|---|
| none (full tree) | 78.1% ± 2.1 | 129 |
| `max_depth` | 81.7% ± 1.9 | 35 |
| `min_samples_leaf` | 81.2% ± 1.9 | 46 |
| `ccp_alpha` pruning | 82.4% ± 1.5 | 20 |

All three rules help by 3 to 4 points. Pruning gave the smallest tree and the lowest spread here.

**Real data.** On breast cancer (same 20 splits), the full tree scored 93.0% with 17 leaves on average, and the pruned tree 93.2% with 8. There was less noise to memorise, so less to gain, but the tree halved in size.

## 9. Assumptions and diagnostics

- **Plot training and validation accuracy against depth or tree size.** A widening gap means overfitting.
- **Choose one rule with CV, not by habit.** Defaults such as `max_depth=5` are guesses.
- **Prefer `min_samples_leaf` over `min_samples_split`.** The leaf rule guarantees no tiny leaves. The split rule only blocks splitting small nodes; a large node can still send 1 point to one side.
- **`min_impurity_decrease` can stop too soon.** XOR (Day 10) has a first split with almost no gain. Pruning grows first, so it can keep such splits when the later ones pay off.
- **Probabilities from deep trees are extreme.** Pure leaves predict 0 or 1. Shallower or pruned trees give softer leaf shares.

## 10. When is it the right choice?

| Stopping rule | Use when |
|---|---|
| `max_depth` | you need a tree a person can read (depth 3 or 4) |
| `min_samples_leaf` | each rule must cover enough cases to trust |
| `ccp_alpha` | you want the best single tree for accuracy and size |
| none | the tree is one of many in a forest (Day 12) |

## 11. Applications

- **Readable rules:** a depth-3 tree for a clinical or credit checklist.
- **Segmentation:** leaves as customer segments with clear definitions.
- **Forests and boosting:** forests use deep unpruned trees; boosting uses shallow ones (Day 13).

## 12. Complexity

| Step | Time |
|---|---|
| grow a tree of depth $D$ | $O(D\, d\, n \log n)$ |
| one weakest-link search | $O(\text{nodes})$ with cached subtree sums; this simple code recomputes them |
| full pruning path | $O(\text{nodes}^2)$ in this code |
| choosing $\alpha$ by $K$-fold CV | $K$ fits per $\alpha$ value, or $K$ paths |

## 13. Interview Q&A

**Q1. Why does a fully grown tree overfit?**
It keeps splitting until leaves are pure, so it separates single noisy points. Training accuracy reaches 100%; test accuracy falls.

**Q2. Name the main stopping rules.**
Maximum depth, minimum points to split, minimum points per leaf, minimum impurity decrease.

**Q3. Pre-pruning or post-pruning?**
Pre-pruning is cheaper. Post-pruning sees the whole tree first, so it can keep a weak split that leads to strong ones.

**Q4. Write the cost-complexity criterion.**
$R_\alpha(T) = R(T) + \alpha |\tilde T|$: training risk plus a price per leaf.

**Q5. What is the weakest link?**
The internal node with the smallest $g(t) = (R(t) - R(T_t))/(|\tilde T_t| - 1)$: the least risk saved per extra leaf.

**Q6. How do you choose $\alpha$?**
Compute the pruning path on the training data. Pick the $\alpha$ with the best cross-validated score.

**Q7. What happens to tree size as label noise grows?**
The full tree grows (81 to 192 leaves from 0% to 30% random labels here). The pruned tree shrinks (29 to 9).

**Q8. `min_samples_split` or `min_samples_leaf`?**
`min_samples_leaf`. It directly bans tiny leaves.

**Q9. Why are leaf probabilities from deep trees poor?**
Pure leaves give 0 or 1. They are overconfident.

**Q10. Do forests prune their trees?**
Usually not. Averaging many deep trees reduces the variance instead.

**Q11. How many leaves can a depth-$D$ binary tree have?**
At most $2^D$.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 8.1.1 | tree pruning, Algorithm 8.1 |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 9.2.2 | cost-complexity pruning |
| Breiman, Friedman, Olshen & Stone (1984), *Classification and Regression Trees* | Ch. 3 | weakest-link pruning and its proof |
| scikit-learn example: [Post pruning decision trees with cost complexity pruning](https://scikit-learn.org/stable/auto_examples/tree/plot_cost_complexity_pruning.html) | all | the alpha path in code |
| scikit-learn user guide: [Minimal cost-complexity pruning](https://scikit-learn.org/stable/modules/tree.html#minimal-cost-complexity-pruning) | 1.10.8 | the exact definitions used |

---

### What's next

**[Random forest →](07_random_forest.md)** (Day 12) Grow many deep trees on bootstrap samples and let them vote.
