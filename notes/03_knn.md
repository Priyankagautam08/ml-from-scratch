# 3 · k-nearest neighbours (Day 5)

[← Day 4 · Classification metrics](02b_classification_metrics.md) · [Overview](../README.md) · **Next: [Gaussian Naive Bayes →](04_naive_bayes.md)**

The simplest classifier that can learn any shape of boundary. There is no training. To label a new point, find the $k$ stored points closest to it and let them vote.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-metrics) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![k-nearest neighbours overview](figures/knn/01_overview.png)

> Code to fill in: [`mlscratch/knn.py`](../mlscratch/knn.py) · Test: `pytest -k knn` · Drill: `python drill.py start knn` · Figure script: [`posts/make_day05_image.py`](../posts/make_day05_image.py)

---

## 1. Intuition

Similar inputs tend to have similar labels. So ask the neighbours.

- **Small $k$:** the boundary follows every point. Low bias, high variance. Panel 1 ($k = 1$) has islands around single points.
- **Large $k$:** the vote averages over a wide area. High bias, low variance. Panel 2 ($k = 25$) is smooth.
- **$k = n$:** always predicts the majority class.

Training accuracy says little here. With $k = 1$ it is 100% whenever no two identical points have different labels, because each point is its own nearest neighbour.

## 2. Model

Let $N_k(x)$ be the $k$ training points closest to $x$.

$$\hat p(y = c \mid x) = \frac{1}{k}\sum_{i \in N_k(x)} \mathbb{1}[y_i = c], \qquad \hat y = \arg\max_c\, \hat p(y = c \mid x)$$

For regression, average the neighbours' targets instead of voting.

Common distances:

| Distance | Formula | Use |
|---|---|---|
| Euclidean (L2) | $\sqrt{\sum_j (a_j - b_j)^2}$ | default for scaled numeric features |
| Manhattan (L1) | $\sum_j \lvert a_j - b_j\rvert$ | less sensitive to one large difference |
| Cosine | $1 - \frac{a \cdot b}{\lVert a\rVert\lVert b\rVert}$ | text and embeddings, where direction matters |
| Hamming | share of positions that differ | categorical or binary features |

**Distance weighting** gives closer neighbours a bigger vote, for example weight $1/d$.

## 3. Objective

kNN has no loss to minimise and no parameters to fit. It is **non-parametric** and **lazy**: all the work happens at prediction time.

The hyperparameters are $k$, the distance and the weighting. Choose them by cross-validation.

A useful theory result (Cover & Hart, 1967): as $n \to \infty$, the 1-NN error is at most **twice the Bayes error**, the best error any classifier could reach.

## 4. Derivation

The loop version computes $n_{test} \times n_{train}$ distances one at a time. Expand the square instead:

$$\lVert a - b\rVert^2 = \lVert a\rVert^2 + \lVert b\rVert^2 - 2\,a^\top b$$

For matrices $A$ ($m \times d$) and $B$ ($n \times d$), that is one column of squared norms, one row of squared norms and one matrix product. Broadcasting adds them into an $m \times n$ matrix.

- Skip the square root. It does not change the order of distances.
- Rounding can produce tiny negative values, so clip at 0.
- For 500 × 2000 points in 50 dimensions on one laptop run, the double loop took about 0.7 s and the vectorised version about 3 ms. The largest difference between them was about 1e-13.

**Why large $k$ lowers variance.** If the $k$ neighbours' labels have independent noise with variance $\sigma^2$, their average has variance $\sigma^2 / k$. The price is bias: more distant neighbours are less like $x$.

## 5. Training / algorithm

1. **Fit:** store $X$ and $y$. Keep the scaler fitted on the training data.
2. **Predict:** scale the query with that same scaler.
3. Compute distances to every training point.
4. Take the $k$ smallest. `np.argpartition` does this in $O(n)$ per query. A full sort is $O(n \log n)$.
5. Vote. Break vote ties by the smallest label.

## 6. Core Python code

```python
import numpy as np


def pairwise_sq_dists(A, B):
    """Squared Euclidean distances, shape (len(A), len(B)), with no Python loop."""
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d2, 0)                      # rounding can give tiny negatives


class KNNClassifier:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.classes, self.y = np.unique(y, return_inverse=True)   # labels -> 0..C-1
        return self

    def predict_proba(self, X):
        d2 = pairwise_sq_dists(np.asarray(X, dtype=float), self.X)
        nn = np.argpartition(d2, self.k - 1, axis=1)[:, :self.k]   # k smallest, unordered
        votes = self.y[nn]                                         # (n_test, k)
        counts = (votes[:, :, None] == np.arange(len(self.classes))).sum(1)
        return counts / self.k

    def predict(self, X):
        return self.classes[self.predict_proba(X).argmax(1)]       # ties -> smallest label


class KNNRegressor(KNNClassifier):
    def fit(self, X, y):
        self.X, self.y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        return self

    def predict(self, X):
        d2 = pairwise_sq_dists(np.asarray(X, dtype=float), self.X)
        nn = np.argpartition(d2, self.k - 1, axis=1)[:, :self.k]
        return self.y[nn].mean(1)
```

Checked against scikit-learn's brute-force kNN on iris, wine and breast cancer, raw and scaled, for $k$ = 1, 5 and 15. Predictions and probabilities were identical in all 18 runs. The regressor matched on the diabetes data.

Two kinds of ties can still cause differences:
- **Vote ties:** `argmax` picks the smallest label, the same rule as scikit-learn.
- **Distance ties:** if several points tie for $k$-th place, which one is kept is arbitrary. The repo's test allows a 5% difference for this.

## 7. Using scikit-learn

```python
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": range(1, 52, 2),
                           "kneighborsclassifier__weights": ["uniform", "distance"]}, cv=5)
grid.fit(X_train, y_train)
```

| Option | Meaning |
|---|---|
| `n_neighbors` | $k$, default 5 |
| `weights` | `"uniform"` or `"distance"` |
| `metric`, `p` | default Minkowski with `p=2`, which is Euclidean |
| `algorithm` | `"auto"`, `"brute"`, `"kd_tree"`, `"ball_tree"` |

Put the scaler **inside the pipeline**. Then each fold fits it on its own training part, and nothing leaks from the validation part.

## 8. Evaluation metrics

Use the [Day 4 metrics](02b_classification_metrics.md). One caution: with $k$ neighbours and uniform weights, the probability can take only $k + 1$ values. ROC curves come out coarse for small $k$, and log-loss can be huge when the vote is unanimous and wrong.

**Wine data** (178 wines, 13 features, 3 classes; 124 train / 54 test; stratified, `random_state=0`). $k$ was chosen among odd values 1–51 by 5-fold cross-validation repeated 10 times, on the training set only:

| | Best $k$ | Cross-validated accuracy | Test accuracy |
|---|---|---|---|
| Raw features | 1 | 0.765 | 0.722 |
| Standardised features | 23 | 0.959 | 0.981 |

The test set is small: 0.981 is 53 of 54 correct. Treat it as an estimate with wide error bars.

Scaling does not always help. On iris, where all features are in centimetres with similar ranges, one split gave 100% raw and 97.8% scaled at $k = 5$. That is one flower out of 45.

## 9. Assumptions and diagnostics

| Assumption | What breaks it | What to do |
|---|---|---|
| Nearby points share labels | noisy labels, irrelevant features | larger $k$, feature selection |
| Features are on comparable scales | one large-range feature | standardise or min–max scale |
| Distance means something | high dimension | PCA, learned embeddings, fewer features |
| Classes are reasonably balanced | rare class outvoted | distance weights, resample training data, tune the threshold |

**Scale.** In the raw wine training data, proline holds **99.8%** of the total variance. Its standard deviation is 325, against 0.22 for hue. Raw Euclidean distance is close to "difference in proline".

**Curse of dimensionality.** Panel 4: 500 uniform random points and a random query, averaged over 50 draws.

| Dimensions | 1 | 2 | 5 | 10 | 50 | 100 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| Nearest / farthest distance | 0.001 | 0.021 | 0.131 | 0.297 | 0.620 | 0.714 | 0.861 | 0.897 |

As the ratio nears 1, "nearest" stops meaning much. Real data often lies near a lower-dimensional surface, so kNN on good embeddings can still work well.

**Irrelevant features hurt.** Adding pure-noise columns to the scaled wine training data ($k = 15$, 5-fold CV, mean of 10 draws):

| Noise features added | 0 | 10 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|
| CV accuracy | 0.952 | 0.948 | 0.892 | 0.827 | 0.766 | 0.649 |

## 10. When is it the right choice?

**Good fit:** small or medium data, few features, irregular boundaries, a quick baseline, search over embeddings, data that grows every day (adding a point needs no retraining).

**Poor fit:** many raw features, strict latency with huge data, tight memory, or a need for feature-level explanations.

## 11. Applications

- **Recommendation:** "users like you also liked".
- **Semantic search and retrieval-augmented generation:** nearest embeddings, usually approximate.
- **Anomaly detection:** a large distance to the $k$-th neighbour is suspicious.
- **Imputation:** fill a missing value from similar rows (`KNNImputer`).
- **Graph building:** a kNN graph turns tabular data into input for a graph neural network.

## 12. Complexity

With $n$ training points, $d$ features and $m$ queries:

| Step | Cost |
|---|---|
| Fit (brute force) | $O(1)$, plus storing $O(nd)$ numbers |
| Distances | $O(mnd)$ |
| Select $k$ per query | $O(n)$ with `argpartition` |
| Memory for the distance matrix | $O(mn)$: process queries in batches |

**KD-trees** give about $O(\log n)$ queries in low dimension and fall back towards brute force above roughly 20 dimensions. **Ball trees** cope somewhat better. For millions of vectors, use **approximate** search such as HNSW or inverted-file indexes (FAISS).

## 13. Interview Q&A

1. **Is kNN parametric?** No. It stores the data, and its complexity grows with $n$.
2. **What happens as $k$ grows?** Bias rises and variance falls. At $k = n$ it predicts the majority class.
3. **Why scale features?** Distance adds up feature differences, so a large-range feature dominates.
4. **How do you choose $k$?** Cross-validation. $\sqrt{n}$ is only a starting guess. Odd $k$ avoids vote ties with two classes.
5. **Why is 1-NN training accuracy 100%?** Each point is its own nearest neighbour (barring duplicates with different labels).
6. **How do you vectorise the distances?** $\lVert a\rVert^2 + \lVert b\rVert^2 - 2a^\top b$ with broadcasting. No loops and no $m \times n \times d$ array.
7. **Why `argpartition` and not `argsort`?** You need the $k$ smallest, not their order: $O(n)$ against $O(n \log n)$.
8. **What is the curse of dimensionality here?** Distances concentrate, so the nearest and farthest points look alike.
9. **How do you serve kNN on 100 million vectors?** Approximate search (HNSW, IVF), quantised vectors, shards. Measure recall@k against brute force.
10. **kNN vs k-means?** kNN is supervised and $k$ counts neighbours. k-means is unsupervised and $k$ counts clusters.
11. **Where does leakage creep in?** Fitting the scaler on all the data, or choosing $k$ on the test set.

## 14. Resources and books

| Resource | Read | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 2.2 and 3.5 | bias–variance through kNN; kNN vs linear regression |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 2 and 13 | curse of dimensionality, nearest-neighbour methods |
| Cover & Hart (1967), *Nearest neighbor pattern classification* | main theorem | the "twice the Bayes error" bound |
| Beyer et al. (1999), *When is "nearest neighbor" meaningful?* | introduction | distance concentration |
| scikit-learn user guide: [Nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html) | algorithms | brute force vs KD-tree vs ball tree |

---

### What's next

**[Gaussian Naive Bayes →](04_naive_bayes.md)** (Day 6) From distances to probabilities: Bayes' rule, the independence assumption and log-space.
