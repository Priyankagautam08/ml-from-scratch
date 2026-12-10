# Project 2 · One tree vs a random forest vs gradient boosting (Day 14)

[← Day 13 · Gradient boosting](08_gradient_boosting.md) · [Overview](../README.md) · **Next: [Linear SVM →](09_svm.md)**

Week 2 built trees, forests and boosting. Today they meet the Day 7 credit data: same 150,000 borrowers, same split, same test rows. The question is the same too: which borrowers will fall 90 days behind in the next two years?

The short answer: a forest and boosting both beat Day 7's logistic regression, by about 0.01 ROC-AUC. That gap is small but real. They tie with each other. One tree is worse than logistic regression. And the trees did not need Day 7's cleaning.

**On this page:** [Setup](#1-setup) · [One tree builder](#2-one-tree-builder-for-all-three-models) · [One tree](#3-one-tree) · [Random forest](#4-random-forest) · [Boosting](#5-gradient-boosting) · [Test results](#6-test-results) · [Findings](#7-what-the-results-say) · [Checks](#8-checks-against-scikit-learn) · [Drills](#9-drills-against-the-clock) · [Interview Q&A](#10-interview-qa) · [Resources](#11-resources)

![Project 2 overview](figures/tree_ensembles/01_overview.png)

> Code: [`projects/tree_ensembles.py`](../projects/tree_ensembles.py) · Run: `python projects/tree_ensembles.py path/to/cs-training.csv` (about 6 minutes on a laptop) · Figure script: [`posts/make_day14_image.py`](../posts/make_day14_image.py)

---

## 1. Setup

- **Data:** Kaggle's [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data), `cs-training.csv`. Not in this repo. See [Project 1](project1_credit_default.md#1-the-data) for the columns.
- **Split:** the Day 7 split. 90,000 train, 30,000 validation, 30,000 test, stratified, `random_state=0`. 6.7% default.
- **Features:** the Day 7 cleaned features (13 columns, with the three flags). Section 7 also runs boosting on the raw columns.
- **Rule:** every choice uses the validation rows. The test rows are used once, at the end.

## 2. One tree builder for all three models

Day 10 searched every threshold of every feature. At 90,000 rows and 300 trees that is slow in NumPy. So today's builder works the way LightGBM and scikit-learn's `HistGradientBoosting` do.

**Step 1: bin each column.** Cut points come from the training rows: up to 254 quantiles per column, or every value when a column has fewer. Each value becomes a small integer, its bin. Count columns keep every value: `NumberOfTimes90DaysLate` has 13 bins. Utilization has 222.

```python
def make_bins(Xtr, n_bins=255):
    edges = []
    for x in Xtr.T:
        u = np.unique(x)
        cuts = (u[1:] + u[:-1]) / 2 if len(u) <= n_bins else np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
        edges.append(cuts)
    return edges


def apply_bins(X, edges):
    return np.stack([np.searchsorted(e, x, side="right") for x, e in zip(X.T, edges)], 1).astype(np.int32)
```

**Step 2: one gain formula.** Every row carries a gradient $g_i$ and a hessian $h_i$. For a node with sums $G$ and $H$, the leaf value and the split gain are

$$
w = \frac{G}{H + \lambda}, \qquad
\text{gain} = \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda}.
$$

The three models only change $g$ and $h$:

| Model | $g_i$ | $h_i$ | Leaf value $G/H$ |
|---|---|---|---|
| one tree | $y_i$ | 1 | share of defaults in the leaf |
| random forest | $y_i \cdot c_i$ | $c_i$ = times row $i$ was drawn in the bootstrap | share of defaults, counting repeats |
| boosting (log loss) | $y_i - p_i$ | $p_i(1 - p_i)$ | one Newton step |

**Why the first row is still Gini.** With $g = y$ and $h = 1$, the gain is $s_L^2/n_L + s_R^2/n_R - s^2/n$, where $s$ counts the defaults. A node's Gini impurity times its size is $2(s - s^2/n)$. So the Gini decrease is exactly twice this gain. For 0/1 labels, a Gini split is a squared-error split. Section 8 checks this against scikit-learn.

**Step 3: histograms, not sorting.** At a node, add up $g$, $h$ and the row counts in each bin with `np.bincount`. A running sum over the bins then gives $G_L$ and $H_L$ for every threshold at once. All columns share one `bincount` call by offsetting each column's codes by `j * 256`.

```python
def grow(B, g, h, c=None, max_depth=6, min_leaf=1, lam=0.0, max_features=None, rng=None, n_bins=256):
    c = h if c is None else c
    d = B.shape[1]
    feat, thr, left, right, value = [], [], [], [], []
    importance = np.zeros(d)

    def node(idx, depth):
        G, H = g[idx].sum(), h[idx].sum()
        k = len(feat)
        feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
        value.append(G / (H + lam) if H + lam > 0 else 0.0)
        if depth == max_depth or c[idx].sum() < 2 * min_leaf:
            return k
        cols = np.arange(d) if max_features is None else np.sort(rng.choice(d, max_features, replace=False))
        m = len(cols)
        codes = (B[np.ix_(idx, cols)] + np.arange(m) * n_bins).ravel()          # one histogram for all columns
        hist = lambda w: np.bincount(codes, weights=np.repeat(w[idx], m), minlength=m * n_bins).reshape(m, n_bins)
        GL, HL, CL = (np.cumsum(hist(w), 1) for w in (g, h, c))
        GR, HR, CR = G - GL, H - HL, c[idx].sum() - CL
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)
        gain[(CL < min_leaf) | (CR < min_leaf) | (HL <= 0) | (HR <= 0) | ~np.isfinite(gain)] = -np.inf
        j, b = np.unravel_index(int(np.argmax(gain)), gain.shape)
        if not gain[j, b] > 1e-12:
            return k
        f = cols[j]; importance[f] += gain[j, b]
        go = B[idx, f] <= b
        feat[k], thr[k] = f, b
        left[k] = node(idx[go], depth + 1)
        right[k] = node(idx[~go], depth + 1)
        return k

    node(np.flatnonzero(c > 0), 0)
    return tuple(np.array(a) for a in (feat, thr, left, right, value)), importance
```

The tree is stored as five flat arrays. Prediction sends every row down at once, one level per loop:

```python
def predict_tree(tree, B):
    feat, thr, left, right, value = tree
    nd = np.zeros(len(B), dtype=np.int64)
    while True:
        i = np.flatnonzero(feat[nd] >= 0)            # rows still at an inner node
        if len(i) == 0:
            return value[nd]
        n = nd[i]
        nd[i] = np.where(B[i, feat[n]] <= thr[n], left[n], right[n])
```

**Speed.** A depth-6 tree takes 0.06 s. A fully grown tree (7,461 leaves) takes 0.7 s. 20 boosting rounds take 0.6 s.

## 3. One tree

Grow on the training rows, score on validation. Depth is the main dial.

| Depth | 1 | 2 | 3 | 4 | 5 | **6** | 8 | 10 | 12 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| leaves | 2 | 4 | 8 | 16 | 32 | **63** | 211 | 557 | 1,118 | 2,312 | 4,934 |
| train ROC-AUC | 0.645 | 0.774 | 0.797 | 0.825 | 0.842 | **0.847** | 0.860 | 0.875 | 0.895 | 0.933 | 0.985 |
| validation ROC-AUC | 0.658 | 0.781 | 0.805 | 0.832 | 0.846 | **0.846** | 0.844 | 0.809 | 0.754 | 0.656 | 0.557 |

Past depth 8, the train score keeps rising while the validation score falls. At depth 20 the tree is close to a random guess on new borrowers. With 6.7% defaults, most deep leaves hold a handful of rows, all 0 or all 1. Their "probabilities" are just 0 and 1.

A minimum leaf size is the other dial. With no depth limit:

| `min_leaf` | 1 | 20 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|---|
| leaves | 7,461 | 1,772 | 919 | 543 | 303 | 163 |
| validation ROC-AUC | 0.607 | 0.790 | 0.828 | 0.845 | 0.848 | 0.855 |

Big leaves give steadier probabilities. `min_leaf = 400` beat the best depth. The script keeps depth 6 for the test run. If you want the best single tree, tune both dials together.

## 4. Random forest

300 trees on bootstrap samples, each split choosing from a few random columns. The forest averages the trees' **leaf probabilities**, as scikit-learn does, not their votes.

Grid on validation, 100 trees each:

| `max_features` | `min_leaf` = 1 | 10 | 50 |
|---|---|---|---|
| 2 | 0.865 | **0.867** | 0.867 |
| 3 ($\approx\sqrt{13}$) | 0.858 | 0.865 | 0.867 |
| 5 | 0.842 | 0.858 | 0.865 |

Two lessons.

1. **Fewer columns per split helped.** Utilization and the late-payment counts dominate. With 2 random columns, a tree often cannot pick them, so it uses the others. The trees become less alike, and averaging them helps more.
2. **Leaves of size 1 hurt.** Here, too, a leaf of 1 borrower gives a probability of 0 or 1. Leaves of 10 fixed most of it.

**Out-of-bag check.** Each bootstrap leaves out about 36.8% of the rows. A row's out-of-bag score averages only the trees that never saw it. This is a free validation score, without a validation set.

```python
w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)     # bootstrap counts as weights
tree, im = grow(B, y * w, w, max_depth=60, min_leaf=min_leaf, max_features=max_features, rng=rng)
out = w == 0
oob_sum[out] += predict_tree(tree, B[out]); oob_n[out] += 1
```

| Trees | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 300 |
|---|---|---|---|---|---|---|---|---|---|
| out-of-bag ROC-AUC | 0.801 | 0.798 | 0.814 | 0.838 | 0.850 | 0.858 | 0.860 | 0.861 | 0.862 |

The out-of-bag ROC-AUC climbs fast, then flattens after about 100 trees (panel 2). The small dip at 2 trees is noise: with so few trees, each row's score comes from just one or two of them. The validation score is 0.868 and the train score is 0.914. Adding trees did not cause overfitting. Deep trees did, through their leaves.

## 5. Gradient boosting

Newton boosting on the log loss, `min_leaf = 20`. After every tree, record the validation log loss. Then keep the number of trees where it was lowest (early stopping).

| Depth | Learning rate | Best number of trees | Validation log loss | Validation ROC-AUC |
|---|---|---|---|---|
| 1 (stumps) | 0.1 | 782 of 800 | 0.1770 | 0.864 |
| **2** | **0.1** | **757 of 800** | **0.1742** | **0.869** |
| 3 | 0.1 | 405 | 0.1743 | 0.869 |
| 5 | 0.1 | 83 | 0.1745 | 0.869 |
| 8 | 0.1 | 40 | 0.1767 | 0.865 |
| 3 | 0.3 | 95 | 0.1751 | 0.868 |
| 3 | 1.0 | 1 | 0.2484 | 0.805 |

What this shows:

- **Deeper trees need fewer rounds and overfit sooner.** Depth 8 is best after 40 trees. Depth 2 is still improving slowly at 757.
- **Depths 2 to 5 tie.** The best log loss differs by 0.0003. Depth 2 won by a hair. With 800 rounds it had nearly flattened. Stumps stay behind because one split cannot capture an interaction such as "young *and* high utilization".
- **Learning rate 1.0 fails.** A full Newton step on a leaf with few defaults jumps to an extreme value. After one tree, the validation loss is already the worst in the table. Small steps work better.

## 6. Test results

Test set, 30,000 borrowers, 2,005 defaults. Logistic regression is the Day 7 model on the same features.

| Model | ROC-AUC | PR-AUC | Brier | Log loss | Defaults in the riskiest 10% |
|---|---|---|---|---|---|
| logistic (Day 7) | 0.856 | 0.387 | 0.0504 | 0.1838 | 53.8% |
| one tree (depth 6) | 0.843 | 0.357 | 0.0502 | 0.1848 | 53.9% |
| random forest (300 trees) | 0.865 | **0.397** | **0.0494** | 0.1792 | 54.9% |
| gradient boosting (757 trees, depth 2) | **0.866** | 0.395 | **0.0494** | **0.1782** | **55.5%** |

**Bootstrap check.** 1,000 resamples of the test set. The 95% interval for each model's ROC-AUC minus logistic regression's:

| Model | AUC − logistic AUC, 95% interval |
|---|---|
| one tree | −0.0181 to −0.0091 |
| random forest | +0.0055 to +0.0126 |
| gradient boosting | +0.0062 to +0.0122 |

Neither interval for the ensembles includes 0. So the ensembles really are better than logistic regression, and one tree really is worse. The forest and boosting are 0.0002 apart, well inside the noise.

## 7. What the results say

**1. One tree is worse than a straight line.** Even at its best depth, one tree loses 0.013 ROC-AUC to logistic regression. A tree with 63 leaves can give only 63 different probabilities. Logistic regression gives every borrower a different score. On a smooth risk like this one, that matters.

**2. The ensembles win, but only by about 0.01.** On Day 7, cleaning moved ROC-AUC by 0.15. Here the model change moves it by 0.01. That still matters for a lender: boosting finds 55.5% of the defaults in its riskiest 10%, against 53.8% for logistic regression. That is about 34 more defaults caught in a review of 3,000 borrowers.

**3. Trees did not need the cleaning.** The same boosting, on the **raw** columns with only a median fill:

| | Raw columns | Day 7 cleaned columns |
|---|---|---|
| logistic regression | 0.707 | 0.856 |
| gradient boosting | **0.865** | 0.866 |

Why trees are robust here:
- A split asks only whether $x \le t$, so `log1p` and scaling change nothing.
- A long tail is just a few rows in the last bin.
- The 96/98 codes sit in their own bin, and the tree can split them off. On Day 7, logistic regression could not.

This does not make cleaning useless. Missing values still need a rule. Flags still help explain a model. Leakage checks still matter. But for trees, the main payoff of cleaning is safety, not score.

**4. Both ensembles give honest probabilities.** Brier 0.0494 and log loss 0.178–0.179, the best in the table. Boosting fits the log loss directly. The forest averages leaf shares, and leaves of 10 or more rows keep those shares away from 0 and 1. A forest with `min_leaf = 1` would give worse probabilities.

**5. Same story about what drives risk.** Share of the total split gain:

| Feature | Forest | Boosting |
|---|---|---|
| utilization | 0.20 | 0.31 |
| times 90+ days late | 0.25 | 0.29 |
| times 30–59 days late | 0.13 | 0.17 |
| times 60–89 days late | 0.12 | 0.10 |
| age | 0.07 | 0.04 |
| debt ratio | 0.06 | 0.03 |
| income | 0.06 | 0.02 |

Day 7's logistic weights put the same four first. The forest spreads gain more evenly. With 2 random columns per split, it often has to split on weaker ones. So gain importance tells you about the model as well as the data. For a decision, use permutation importance on validation rows.

## 8. Checks against scikit-learn

The checks feed the **binned** integer columns to scikit-learn, so both sides see the same thresholds.

| Model | scikit-learn class | Result |
|---|---|---|
| one tree, depth 3 | `DecisionTreeClassifier(max_depth=3)` | identical test predictions |
| one tree, depth 6 | `DecisionTreeClassifier(max_depth=6)` | identical train predictions; 3 of 30,000 test rows differ |
| boosting, depth 3, 300 trees | `HistGradientBoostingClassifier(max_depth=3, max_leaf_nodes=None, min_samples_leaf=20, l2_regularization=0, early_stopping=False)` | test predictions within 4e-9 |
| boosting, depth 5, first tree | same | within 2e-16 once $g$ and $h$ are rounded to float32 |

Two differences to explain, because an interviewer may ask about them.

- **The 3 test rows.** Inside a node, some bins hold no training rows. Any cut in that gap splits the training rows the same way, so the gain ties. This code takes the lowest bin. scikit-learn takes the midpoint between the training values on either side. Training predictions agree. A few test rows that fall in the gap go different ways. Deeper trees have more such gaps, and also more exact ties between columns.
- **Depth 5 boosting.** scikit-learn stores the gradients and hessians as float32. When two splits have almost the same gain, rounding can change which one wins. In float64 the first depth-5 tree differs by up to 0.037. With $g$ and $h$ rounded to float32 first, it matches to 2e-16. So the code and the library compute the same thing.

## 9. Drills against the clock

Week 2 ends with two timed re-drills. Today's project leaned on trees and boosting, so drill those. 25 minutes each, without notes:

```bash
python drill.py start decision_tree
python drill.py start gradient_boosting
```

When the timer stops, test your version:

```bash
python drill.py check decision_tree
python drill.py check gradient_boosting
```

If either took longer than 25 minutes, write the histogram `grow` above from memory tomorrow. It is the same algorithm with a faster inner loop.

## 10. Interview Q&A

**Q1. Your random forest and your gradient boosting score the same. Which do you ship?**
Look past ROC-AUC. Here they also tie on Brier score. The forest is easier to tune and trains its trees in parallel. Boosting is smaller to store and faster to score. Latency, retraining cost and monitoring decide, not 0.0002 AUC.

**Q2. Why is one tree worse than logistic regression here?**
A tree gives one probability per leaf, so its scores come in a few steps. Risk here changes smoothly with utilization and late payments. Deep trees fix the steps but overfit. Ensembles average many trees and get smooth scores without that.

**Q3. Why do trees not need log transforms or scaling?**
A split only compares $x$ with a threshold. Any order-preserving transform moves the thresholds but keeps the same partitions. Scaling matters for distance and gradient methods (kNN, logistic regression), not for trees.

**Q4. What is histogram-based splitting, and what does it cost?**
Bin each feature into at most 255 values once. Then a node's best split needs one pass to build the bin sums and one running sum over the bins, $O(n \cdot d)$ per level, with no sorting. The cost is that thresholds can only sit between bins. That rarely matters at 255 bins.

**Q5. Show that the Gini split and the squared-error split agree for 0/1 labels.**
For a node with $n$ rows and $s$ positives, $p = s/n$. Its size-weighted Gini is $n \cdot 2p(1-p) = 2(s - s^2/n)$. Its squared error around $p$ is $s - s^2/n$. One is twice the other, so both rank splits the same way.

**Q6. How do you choose the number of boosting rounds?**
Track the validation loss after each tree and keep the best round (early stopping). Use the loss you care about, here log loss. Never pick it on the test set.

**Q7. Why did learning rate 1.0 break boosting here?**
Each leaf takes a Newton step $G/H$. In a small leaf with few defaults, $H$ is tiny and the step is huge. Shrinkage (0.1) and a minimum leaf size or $\lambda$ keep steps safe.

**Q8. What does `max_features` do in a forest, and why did 2 beat 5?**
It limits the columns each split may use. Small values make the trees differ more, so averaging cancels more of their errors. A few strong columns dominate this data. Without the limit, most trees would look alike.

**Q9. What is out-of-bag error?**
Each tree's bootstrap misses about 36.8% of the rows ($(1 - 1/n)^n \to e^{-1}$). Score each row with only the trees that missed it. You get a validation estimate for free.

**Q10. The forest's top feature is "times 90+ days late", boosting's is utilization. Which is right?**
Neither, by this measure. Gain importance depends on how the model was built. Correlated features share credit, and `max_features` moves credit to weaker columns. Use permutation importance on held-out rows, or SHAP, and expect correlated features to share.

**Q11. Boosting got 0.865 on raw data. Should you skip cleaning?**
No. Cleaning still fixes leakage, defines missing values and keeps a model explainable. Without it, a later change in a code like 98 would quietly change the model. But do not expect it to add much ROC-AUC for trees.

## 11. Resources

| Resource | Section | Why |
|---|---|---|
| Ke et al. (2017), *LightGBM: A highly efficient gradient boosting decision tree*, NeurIPS | histogram algorithm | histogram splits, as in section 2 |
| Chen & Guestrin (2016), *XGBoost: A scalable tree boosting system*, KDD | Sec. 2 | the $G^2/(H+\lambda)$ gain and Newton leaf values |
| scikit-learn user guide: [Histogram-based gradient boosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting) | whole section | the library version of today's builder |
| Grinsztajn, Oyallon & Varoquaux (2022), *Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS Datasets and Benchmarks | results | why trees handle uninformative features and irregular shapes |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 10, 15 | boosting and random forests, with the theory |

---

### What's next

**[Linear SVM →](09_svm.md)** (Day 15) Week 3 starts with margins.
