# 5b · Choosing k (Day 9)

[← Day 8 · K-means and k-means++](05_kmeans.md) · [Overview](../README.md) · **Next: [Decision tree (CART) →](06_decision_tree.md)**

K-means needs $k$ before it starts. Inertia cannot choose it, because inertia always falls as $k$ grows. With $k = n$ it is zero. This page covers four rules that try: the elbow, the silhouette, the gap statistic and stability. They often disagree. Sometimes that is because the data has more than one honest answer.

**On this page:** [Intuition](#1-intuition) · [The four rules](#2-the-four-rules) · [Silhouette](#3-the-silhouette) · [Gap statistic](#4-the-gap-statistic) · [Stability](#5-stability) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Results](#8-results-on-four-datasets) · [Pitfalls](#9-pitfalls) · [In practice](#10-choosing-k-in-practice) · [Drills](#11-drills) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Choosing k overview](figures/choosing_k/01_overview.png)

> Figure script: [`posts/make_day09_image.py`](../posts/make_day09_image.py) · Today's drills: `python drill.py start knn` and `python drill.py start naive_bayes`

---

## 1. Intuition

Adding a centre always helps a little. The question is when it stops helping **more than you would expect by chance**. Each rule below defines "more than chance" differently:

- **Elbow:** the gain suddenly gets small.
- **Silhouette:** points are much closer to their own cluster than to the next one.
- **Gap statistic:** the data is tighter than uniform random data with the same range.
- **Stability:** two runs on different subsamples give the same clusters.

## 2. The four rules

| Rule | Picks | Needs | Weak spot |
|---|---|---|---|
| Elbow | where the inertia curve bends | one fit per $k$ | often no clear bend; judged by eye |
| Silhouette | highest mean $s(i)$ | all pairwise distances | favours few, well-separated groups; $k \ge 2$ only |
| Gap statistic | smallest $k$ with $\text{Gap}(k) \ge \text{Gap}(k{+}1) - s_{k+1}$ | $B$ fits on random data per $k$ | slow; sensitive to the reference data and the seed |
| Stability | highest agreement between subsample fits | many fits per $k$ | a stable answer can still be the coarse one |

## 3. The silhouette

For point $i$ in cluster $A$:

$$a(i) = \text{mean distance from } i \text{ to the other points of } A$$

$$b(i) = \min_{B \ne A} \text{ mean distance from } i \text{ to the points of } B$$

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$$

- $s(i)$ near 1: well inside its cluster.
- near 0: on a border.
- below 0: closer to another cluster than its own.

A point alone in its cluster gets $s(i) = 0$. The score for a clustering is the mean of $s(i)$. Pick the $k$ with the highest mean.

## 4. The gap statistic

Tibshirani, Walther and Hastie (2001). Compare $\log W_k$ (the log inertia) with what uniform data would give.

1. Fit k-means on the data. Record $\log W_k$.
2. Draw $B$ reference data sets, uniform over the data's bounding box. Fit k-means on each and record $\log W^*_{kb}$.
3. $\text{Gap}(k) = \frac{1}{B}\sum_b \log W^*_{kb} - \log W_k$, and $s_k = \text{sd}_b(\log W^*_{kb})\sqrt{1 + 1/B}$.
4. Pick the smallest $k$ with $\text{Gap}(k) \ge \text{Gap}(k+1) - s_{k+1}$.

Unlike the silhouette, it can choose $k = 1$: "there are no clusters here".

## 5. Stability

Good clusters should not depend on which points you happened to sample.

1. Draw two random 80% subsamples.
2. Fit k-means on each.
3. Label **all** points with both models. Compare the two labelings with the adjusted Rand index (ARI). It ignores how clusters are numbered.
4. Average over 20 pairs. Pick the $k$ with the highest mean.

## 6. Core Python code

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari


def sq_dists(X, C):
    return np.maximum((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :], 0)


def silhouette_samples(X, labels):
    """s(i) = (b − a) / max(a, b) for every point."""
    D = np.sqrt(sq_dists(X, X)); ks = np.unique(labels); n = len(X)
    M = np.stack([D[:, labels == c].sum(1) for c in ks], 1)        # sum of distances to each cluster
    size = np.array([(labels == c).sum() for c in ks]); own = np.searchsorted(ks, labels)
    a = M[np.arange(n), own] / np.maximum(size[own] - 1, 1)       # leave the point itself out
    M = M / size; M[np.arange(n), own] = np.inf; b = M.min(1)
    s = (b - a) / np.maximum(a, b); s[size[own] == 1] = 0
    return s


def gap_pick(X, ks, B=10, seed=0):
    rng = np.random.default_rng(seed); lo, hi = X.min(0), X.max(0); G, S = [], []
    for k in ks:
        w = np.log(KMeans(k, n_init=5, random_state=seed).fit(X).inertia_)
        wb = np.array([np.log(KMeans(k, n_init=5, random_state=seed).fit(rng.uniform(lo, hi, X.shape)).inertia_)
                       for _ in range(B)])
        G.append(wb.mean() - w); S.append(wb.std() * np.sqrt(1 + 1 / B))
    return next((ks[i] for i in range(len(ks) - 1) if G[i] >= G[i + 1] - S[i + 1]), ks[-1])


def stability(X, k, pairs=20, frac=0.8, seed=0):
    rng = np.random.default_rng(seed); n = len(X); sc = []
    for p in range(pairs):
        i1, i2 = (rng.choice(n, int(frac * n), replace=False) for _ in range(2))
        sc.append(ari(KMeans(k, n_init=3, random_state=p).fit(X[i1]).predict(X),
                      KMeans(k, n_init=3, random_state=p + 1000).fit(X[i2]).predict(X)))
    return np.mean(sc)


def choose_k(X, ks=range(2, 11)):
    sil = {k: silhouette_samples(X, KMeans(k, n_init=10, random_state=0).fit(X).labels_).mean() for k in ks}
    stab = {k: stability(X, k) for k in ks}
    return max(sil, key=sil.get), gap_pick(X, [1, *ks]), max(stab, key=stab.get)
```

This page uses scikit-learn's `KMeans` for speed. Swap in the Day 8 class if you like; the rules do not change.

**Checked against scikit-learn.** On iris with $k = 3$, `silhouette_samples` matches `sklearn.metrics.silhouette_samples` to about 4e-9. The small gap comes from computing distances with the $\lVert x\rVert^2 - 2x\cdot c + \lVert c\rVert^2$ formula, which loses a few digits for nearby points.

## 7. Using scikit-learn

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

for k in range(2, 11):
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    print(k, silhouette_score(X, labels), calinski_harabasz_score(X, labels), davies_bouldin_score(X, labels))
```

| Score | Better | Note |
|---|---|---|
| `silhouette_score` | higher | $O(n^2)$; pass `sample_size` on big data |
| `calinski_harabasz_score` | higher | between-cluster ÷ within-cluster spread; fast |
| `davies_bouldin_score` | lower | average similarity of each cluster to its closest one |

scikit-learn has no gap statistic or stability function. The code above fills that.

## 8. Results on four datasets

$k$ from 2 to 10 (1 to 10 for the gap). k-means with `n_init=10` for every $k$. Wine is standardised first.

| Data | Known groups | Silhouette | Gap (5 seeds) | Stability |
|---|---|---|---|---|
| 4 blobs | 4 | **4** | **4** | 3 |
| iris | 3 species | 2 | 6–8 | 2 |
| wine | 3 cultivars | **3** | 3–4 | **3** |
| 3 pairs of blobs | 3 or 6 | **3** | **3** | **3**, with 6 almost tied |

**Elbow.** On the 4 blobs the bend is clear: inertia falls to 16% of its $k = 1$ value at $k = 4$, then only to 14% at $k = 5$. On digits (10 classes) there is no bend. Inertia is still 54% of its $k = 1$ value at $k = 10$, and keeps falling smoothly.

**Iris.** Silhouette is 0.68 at $k = 2$ and 0.55 at $k = 3$. But agreement with the species (ARI) is 0.54 at $k = 2$ and 0.73 at $k = 3$. Versicolor and virginica overlap. Two groups really are tighter. The rule did its job; the species are just not two clean clusters.

**4 blobs and stability.** Two of the four blobs touch. Even at $k = 4$, ARI with the true blobs is 0.83. Stability prefers 3 (0.99 vs 0.95), because the split between the touching pair moves between subsamples.

**3 pairs of blobs.** Six blobs, in three close pairs. Stability is 1.000 at $k = 3$ and 0.997 at $k = 6$, with a dip between. Silhouette is 0.89 at 3 and 0.66 at 6. Both are right. The data has structure at two scales.

**Gap and the seed.** The gap's choice moved with the random seed: on iris it picked 6, 6, 8, 8 and 8 over five seeds; on wine 4, 4, 4, 3 and 4. On the blobs and the pairs it was steady.

## 9. Pitfalls

- **"The true k" may not exist.** Species, cultivars and digit classes are labels people chose. Clusters are shapes in feature space. They need not match.
- **Scaling changes the answer.** Every rule uses distances. Standardise, or choose units with care.
- **The silhouette cannot say "no clusters".** It needs $k \ge 2$. Use the gap statistic, or look at the data, to check $k = 1$.
- **Silhouette is $O(n^2)$.** On large data, compute it on a random sample.
- **Local optima.** A bad k-means run at one $k$ makes that $k$ look bad. Use several restarts for every $k$.
- **Do not tune $k$ on the labels.** If you have labels, you are doing classification. ARI against labels is for checking a method, as here.

## 10. Choosing k in practice

1. Plot inertia and silhouette for a range of $k$. Look for agreement.
2. Check stability for the few candidates that remain.
3. Look at the clusters: sizes, centres, a 2-D plot.
4. Let the use decide. A marketing team may want 5 segments it can act on, even if 7 is a little tighter.
5. If no $k$ stands out, the data may not have clear clusters. Say so.

## 11. Drills

The Day 9 plan adds two timed re-drills. 25 minutes each, without notes:

```bash
python drill.py start knn
python drill.py start naive_bayes
```

When the timer stops:

```bash
python drill.py check knn
python drill.py check naive_bayes
```

## 12. Complexity

For $k$ from 1 to $K$, with $T$ Lloyd iterations and $r$ restarts:

| Rule | Cost |
|---|---|
| elbow | $O(K \cdot r \cdot T \cdot nKd)$, just the k-means fits |
| silhouette | the fits plus $O(n^2 d)$ per $k$ |
| gap statistic | $(B + 1)$ times the fits |
| stability | $2 \times$ pairs times the fits |

## 13. Interview Q&A

**Q1. Why can't you choose $k$ by minimising inertia?**
Inertia always falls as $k$ grows. At $k = n$ it is zero.

**Q2. Define the silhouette.**
$s(i) = (b - a)/\max(a, b)$. $a$ is the mean distance to the point's own cluster. $b$ is the mean distance to the nearest other cluster. Average over points.

**Q3. What does a negative silhouette mean?**
The point is closer, on average, to another cluster than to its own. It is probably misassigned, or the clusters overlap.

**Q4. The silhouette picks $k = 2$ on iris, which has 3 species. Is it wrong?**
No. Two species overlap in these measurements, so two groups are tighter. Clusters in feature space need not match labels.

**Q5. What does the gap statistic add?**
A null model. It compares the data with uniform random data. It can also choose $k = 1$.

**Q6. How do you measure stability?**
Fit on two subsamples, label all points with both, and compare with the adjusted Rand index. Average over many pairs.

**Q7. Why the adjusted Rand index and not plain accuracy?**
Cluster numbers are arbitrary. ARI compares which pairs of points are grouped together, so numbering does not matter. It is adjusted so that chance scores 0.

**Q8. Two rules disagree. What do you do?**
Look at both clusterings. The data may have structure at two scales, as with the 3 pairs of blobs. Let the use decide.

**Q9. How do you compute the silhouette on a million points?**
On a random sample of a few thousand points. `silhouette_score` has a `sample_size` argument.

**Q10. Name two other cluster scores.**
Calinski–Harabasz (higher is better) and Davies–Bouldin (lower is better). Both are faster than the silhouette.

**Q11. Can k-means tell you there are no clusters?**
No. It always returns $k$ groups. Check with the gap statistic at $k = 1$, or with a plot.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 12.4.3 | practical issues in clustering |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 14.3.11 | choosing the number of clusters, the gap idea |
| Rousseeuw (1987), *Silhouettes: a graphical aid to the interpretation and validation of cluster analysis*, J. Comp. Appl. Math. | definition | the original silhouette |
| Tibshirani, Walther & Hastie (2001), *Estimating the number of clusters in a data set via the gap statistic*, JRSS B | the rule | the gap statistic |
| von Luxburg (2010), *Clustering stability: an overview*, Foundations and Trends in ML | sections 1–3 | when stability works and when it does not |
| scikit-learn user guide: [Clustering performance evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation) | all | the scores in section 7 |

---

### What's next

**[Decision tree (CART) →](06_decision_tree.md)** (Day 10) Gini, entropy and the best split.
