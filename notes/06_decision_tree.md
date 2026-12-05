# 6 · Decision tree (CART), part I: the best split (Day 10)

[← Day 9 · Choosing k](05b_choosing_k.md) · [Overview](../README.md) · **Next: [Random forest →](07_random_forest.md)**

A decision tree asks yes/no questions about one feature at a time: *is petal length ≤ 2.45?* Each answer sends the point left or right, until it reaches a leaf that gives a class. Today covers one question: how the tree picks each split. Day 11 covers growing the full tree, when to stop, and overfitting.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Impurity measures](#4-impurity-measures) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Gini or entropy?](#8-gini-or-entropy) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Decision tree overview](figures/decision_tree/01_overview.png)

> Code to fill in: [`mlscratch/decision_tree.py`](../mlscratch/decision_tree.py) · Test: `pytest -k decision_tree` · Drill: `python drill.py start decision_tree` · Figure script: [`posts/make_day10_image.py`](../posts/make_day10_image.py)

---

## 1. Intuition

You want each question to make the groups purer. A node with 50 cats and 50 dogs is as mixed as it gets. A split that sends 48 cats left and 46 dogs right is a good question.

So: give each node an **impurity** score. For every feature and every threshold, measure how much the split lowers impurity, weighted by child size. Take the best one. Repeat inside each child.

## 2. Model

A tree splits feature space into boxes with axis-parallel walls. Each leaf is a box and predicts the majority class of the training points in it. For a split on feature $j$ at threshold $t$:

$$\text{left} = \{x : x_j \le t\}, \qquad \text{right} = \{x : x_j > t\}$$

CART (Breiman et al., 1984) always splits in two. Other algorithms, such as ID3 and C4.5, can split a categorical feature into many branches.

## 3. Objective

For a node with $n$ points split into children of sizes $n_L$ and $n_R$:

$$\text{gain} = I(\text{parent}) - \frac{n_L}{n} I(\text{left}) - \frac{n_R}{n} I(\text{right})$$

Pick the feature and threshold with the largest gain. With entropy as $I$, the gain is called **information gain**.

Finding the best whole tree is NP-hard. CART is **greedy**: it picks the best split now and never looks back.

## 4. Impurity measures

With class shares $p_1, \dots, p_C$ in a node:

| Measure | Formula | Pure node | Two classes, 50/50 |
|---|---|---|---|
| Gini | $1 - \sum_c p_c^2$ | 0 | 0.5 |
| Entropy | $-\sum_c p_c \log_2 p_c$ | 0 | 1 bit |
| Misclassification error | $1 - \max_c p_c$ | 0 | 0.5 |

**Gini** is the chance that two points drawn at random from the node have different classes. **Entropy** is the average number of bits needed to name a point's class.

**Why not misclassification error?** It is a straight "tent" (panel 1), so it often cannot tell splits apart. A parent with 400 of each class:

| Split | Children (class 0, class 1) | Error after | Gini after | Entropy after (bits) |
|---|---|---|---|---|
| A | (300, 100) and (100, 300) | 0.250 | 0.375 | 0.811 |
| B | (200, 400) and (200, 0) | 0.250 | 0.333 | 0.689 |

Error calls it a tie. Gini and entropy prefer B, which makes one child pure. That pure child never needs another split. Because Gini and entropy are strictly concave, any split that changes the class shares lowers them. Error can stay flat.

## 5. Training / algorithm

```
best_split(node):
    for each feature j:
        sort the node's points by x_j
        sweep left to right, moving one point at a time from right child to left child
        update the class counts on each side, compute the gain
        only allow cuts between two different values; threshold = their midpoint
    return the feature and threshold with the largest gain
```

The sweep is the key trick. Recounting both children for every threshold costs $O(n)$ per threshold, so $O(n^2)$ per feature. Keeping running counts after one sort costs $O(n \log n)$. Panel 3 times both on this Mac: about 800× faster at 4,000 rows. They return the same split.

## 6. Core Python code

```python
import numpy as np


def gini(counts):
    p = counts / counts.sum(-1, keepdims=True)
    return 1 - (p ** 2).sum(-1)


def entropy(counts):
    p = counts / counts.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(p), 0).sum(-1)


def best_split_feature(x, Y, imp):
    """One feature. Y is one-hot labels, shape (n, classes). Returns (gain, threshold)."""
    order = np.argsort(x, kind="stable"); xs, Ys = x[order], Y[order]
    left = np.cumsum(Ys, 0)[:-1]; total = Ys.sum(0); right = total - left     # running class counts
    n = len(x); nl = np.arange(1, n)
    gain = imp(total[None])[0] - (nl * imp(left) + (n - nl) * imp(right)) / n
    gain[xs[1:] == xs[:-1]] = -np.inf                                      # no cut between equal values
    i = int(np.argmax(gain))
    return gain[i], (xs[i] + xs[i + 1]) / 2


def best_split(X, Y, imp):
    best = (-np.inf, None, None)
    for j in range(X.shape[1]):
        g, t = best_split_feature(X[:, j], Y, imp)
        if g > best[0] + 1e-12:                                            # ties go to the first feature
            best = (g, j, t)
    return best                                                            # (gain, feature, threshold)


def grow(X, Y, depth, max_depth, imp=gini):
    """Minimal recursive tree; Day 11 adds stopping rules and pruning."""
    counts = Y.sum(0)
    if depth == max_depth or (counts > 0).sum() == 1:
        return counts                                                      # leaf: class counts
    g, j, t = best_split(X, Y, imp)
    if j is None or g <= 0:
        return counts
    m = X[:, j] <= t
    return (j, t, grow(X[m], Y[m], depth + 1, max_depth, imp), grow(X[~m], Y[~m], depth + 1, max_depth, imp))


def predict(node, X):
    out = []
    for x in X:
        nd = node
        while isinstance(nd, tuple):
            j, t, l, r = nd; nd = l if x[j] <= t else r
        out.append(nd.argmax())
    return np.array(out)
```

Use it with `Y = (y[:, None] == np.unique(y)).astype(float)`. `predict` returns class positions; map them back with `np.unique(y)[pred]`.

## 7. Using scikit-learn

```python
from sklearn.tree import DecisionTreeClassifier, export_text

tree = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=0).fit(X, y)
print(export_text(tree, feature_names=feature_names))
```

| Parameter | Default | Notes |
|---|---|---|
| `criterion` | `"gini"` | also `"entropy"` and `"log_loss"` (the same thing) |
| `splitter` | `"best"` | `"random"` draws thresholds at random (as in extra-trees) |
| `max_depth` | None | grows until leaves are pure; Day 11 |
| `random_state` | None | features are visited in a random order, so ties between features can break differently |

**Checked against scikit-learn.** Depth-6 trees on iris, wine, breast cancer and digits, with Gini and with entropy: 172 internal nodes. At every node, `best_split` on that node's points finds the same gain as scikit-learn's chosen split, to about 1e-15. At 50 of the 172 nodes the two chose a different feature with exactly the same gain. That is a tie, not an error. On iris the very first split is one: *petal length ≤ 2.45* and *petal width ≤ 0.8* both separate setosa perfectly.

Because of those ties, full trees can differ. Over 10 random splits at depth 4, the two trees' test predictions agreed on 95% (wine) to 99.5% (digits) of points.

## 8. Gini or entropy?

| Data | Same root feature (200 bootstraps) | Test accuracy, Gini | Test accuracy, entropy |
|---|---|---|---|
| iris | 95% | 95.4% | 95.2% |
| wine | 57% | 91.2% | 92.9% |
| breast cancer | 86% | 92.7% | 93.1% |
| digits | 12% | 84.8% | 85.7% |

Accuracy: fully grown scikit-learn trees, mean over 30 random 70/30 splits. The per-split differences had a standard deviation of 1.6 to 3.7 points, so most gaps here are within noise.

They often choose different first questions when several features are nearly as good, as with 64 digit pixels. The final accuracy barely moves. Gini is a little cheaper (no logarithm), which is why it is the default.

## 9. Assumptions and diagnostics

- **No scaling needed.** Splits depend only on the order of values. Any monotone change of a feature gives the same tree.
- **Axis-parallel walls.** A diagonal boundary needs a staircase of many splits. Rotating the data can help.
- **Greedy splits miss interactions.** Panel 4: XOR. The perfect first cut ($x_1 \le 0$) gains only 0.00004 in Gini, because alone it leaves both halves 50/50. The greedy tree picks a noise split instead ($x_2 \le -0.46$, gain 0.0026). Test accuracy: 49.6% at depth 1, 76.4% at depth 2, 99.8% at depth 3. The best depth-2 tree is perfect.
- **Unstable.** A small change in the data can change the root, and everything below it. On wine, Gini and entropy picked different root features in 43% of bootstraps. Random forests (Day 12) turn this weakness into a strength.
- **Bias toward many-valued features.** A feature with more distinct values offers more thresholds, so more chances to look good by luck.

## 10. When is it the right choice?

| Good fit | Poor fit |
|---|---|
| you need rules a person can read | smooth or diagonal boundaries |
| mixed feature types, no scaling | small data where one split changes everything |
| interactions and thresholds ("age > 60 and dose > 5") | best accuracy on tabular data: use forests or boosting |
| a base learner for forests and boosting | extrapolation: a tree predicts flat outside the data |

## 11. Applications

- **Credit and insurance rules** that a regulator can read.
- **Clinical decision rules**, such as triage checklists.
- **Base learners** in random forests, XGBoost and LightGBM.
- **Feature screening:** which features a tree uses first.

## 12. Complexity

| Step | Time |
|---|---|
| best split at a node with $n$ points, $d$ features | $O(d\, n \log n)$ with sorting; $O(d\, n^2)$ without |
| one level of the tree | $O(d\, n \log n)$ in total |
| a tree of depth $D$ | $O(D\, d\, n \log n)$ |
| prediction | $O(D)$ per point |

Libraries sort each feature once at the root and reuse the order. Histogram methods (LightGBM) bin values first and cost $O(n)$ per feature.

## 13. Interview Q&A

**Q1. How does a decision tree choose a split?**
For every feature and threshold, compute the impurity decrease weighted by child sizes. Take the largest.

**Q2. Define Gini impurity and entropy.**
Gini $= 1 - \sum p_c^2$. Entropy $= -\sum p_c \log_2 p_c$. Both are 0 for a pure node and largest for an even mix.

**Q3. Why not use misclassification error to choose splits?**
It is piecewise linear, so it can rate different splits equally. Example: (300,100)|(100,300) and (200,400)|(200,0) both have error 0.25, but Gini prefers the second.

**Q4. Gini or entropy?**
They usually give similar trees. Gini skips the logarithm, so it is slightly faster. Accuracy differences are mostly noise.

**Q5. Which thresholds do you try?**
Midpoints between consecutive distinct sorted values. Other thresholds give the same partition.

**Q6. How do you make split search fast?**
Sort once per feature. Sweep, moving one point at a time and updating class counts. $O(n \log n)$ instead of $O(n^2)$.

**Q7. Is the greedy tree optimal?**
No. Finding the best tree is NP-hard. Greedy splits miss interactions like XOR, where no single cut helps.

**Q8. Do trees need feature scaling?**
No. Only the order of values matters.

**Q9. How do trees handle categorical features?**
One-hot encoding, or ordering categories by their class share and then splitting like a number. For two classes that ordering gives the best binary split.

**Q10. Why are single trees unstable?**
A small change can flip the root split, which changes everything below. Averaging many trees fixes this.

**Q11. What is information gain?**
The entropy decrease from a split. It equals the mutual information between the split and the class.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 8.1 | trees for regression and classification |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 9.2 | CART, impurity measures, why not error |
| Breiman, Friedman, Olshen & Stone (1984), *Classification and Regression Trees* | Ch. 4 | the original CART |
| Quinlan (1986), *Induction of decision trees*, Machine Learning | ID3 | information gain |
| Raileanu & Stoffel (2004), *Theoretical comparison between the Gini index and information gain criteria*, Annals of Math. and AI | results | how rarely they disagree in theory |
| scikit-learn user guide: [Decision trees](https://scikit-learn.org/stable/modules/tree.html) | all | parameters and the math |

---

### What's next

**[Day 11 · Decision tree II](06b_tree_growth.md):** recursive growth, stopping rules, depth vs overfitting, plus a drill.

**[Random forest →](07_random_forest.md)** (Day 12) Many unstable trees, averaged.
