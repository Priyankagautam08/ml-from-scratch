# 5 · K-means and k-means++ (Day 8)

[← Day 7 · Project 1: credit default](project1_credit_default.md) · [Overview](../README.md) · **Next: [Decision tree (CART) →](06_decision_tree.md)**

The first unsupervised algorithm. There are no labels. K-means splits the data into $k$ groups so that points sit close to their group's centre. The algorithm is four lines long. The hard part is where it starts.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-metrics) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![K-means overview](figures/kmeans/01_overview.png)

> Code to fill in: [`mlscratch/kmeans.py`](../mlscratch/kmeans.py) · Test: `pytest -k kmeans` · Drill: `python drill.py start kmeans` · Figure script: [`posts/make_day08_image.py`](../posts/make_day08_image.py)

---

## 1. Intuition

Drop $k$ pins on a map. Each house joins its nearest pin. Move each pin to the middle of its houses. Houses may now be nearer a different pin, so they switch. Repeat until nothing moves.

That is Lloyd's algorithm. Each step can only move a pin a short way. So if two pins start in the same town, they usually stay there, and some other town gets no pin. Panel 1 shows this: from random starting points, 5 of 25 clusters end with no centre.

## 2. Model

A clustering is $k$ centres $\mu_1, \dots, \mu_k$. Each point belongs to its nearest centre:

$$c(x) = \arg\min_j \lVert x - \mu_j \rVert^2$$

So the space is split into $k$ regions with straight borders (a Voronoi diagram). Every cluster is convex.

## 3. Objective

Minimise the **inertia**, the within-cluster sum of squares:

$$J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2$$

Finding the global minimum is NP-hard, even for $k = 2$ in general dimension. Lloyd's algorithm finds a local minimum.

## 4. Derivation

Lloyd's algorithm is coordinate descent on $J$. It fixes one set of variables and solves exactly for the other.

**Assignment step (fix $\mu$, choose $c$).** Each term $\lVert x_i - \mu_{c(i)}\rVert^2$ depends only on $c(i)$. The best choice is the nearest centre.

**Update step (fix $c$, choose $\mu$).** For cluster $j$ with point set $S_j$:

$$\frac{\partial}{\partial \mu_j} \sum_{i \in S_j} \lVert x_i - \mu_j \rVert^2 = -2 \sum_{i \in S_j} (x_i - \mu_j) = 0 \;\Rightarrow\; \mu_j = \frac{1}{|S_j|} \sum_{i \in S_j} x_i$$

**Why it converges.** Neither step can raise $J$. There are finitely many ways to split $n$ points into $k$ groups. So $J$ stops falling after finitely many steps. Panel 2 shows every curve going down or flat, never up.

**Why it can stop at a bad answer.** The steps are local. A centre moves to the mean of the points that are already nearest to it. It cannot jump to an empty cluster far away.

**k-means++ seeding** (Arthur and Vassilvitskii, 2007). Pick the first centre uniformly at random. Pick each next centre with probability proportional to $D(x)^2$, the squared distance from $x$ to its nearest chosen centre. Far-away points are likely to be picked, so the centres spread out. The expected inertia after seeding alone is at most $8(\ln k + 2)$ times the optimum.

**Greedy k-means++.** At each step, draw several $D^2$ candidates and keep the one that lowers the total $\sum D(x)^2$ most. scikit-learn does this by default, with $2 + \lfloor \ln k \rfloor$ candidates.

## 5. Training / algorithm

```
choose k starting centres        (random points, k-means++ or greedy k-means++)
repeat:
    assign every point to its nearest centre
    move every centre to the mean of its points
until the centres move less than tol
repeat everything n_init times and keep the run with the lowest inertia
```

**Empty clusters.** If no point picks a centre, its mean is undefined. This code leaves that centre where it was. scikit-learn moves it to a point far from its current centre.

## 6. Core Python code

```python
import numpy as np


def sq_dists(X, C):
    """Squared distance from every row of X to every centre: ||x||² − 2x·c + ||c||²."""
    return np.maximum((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :], 0)


def init_random(X, k, rng):
    return X[rng.choice(len(X), k, replace=False)]


def init_pp(X, k, rng):
    """k-means++: first centre uniform, each next one with probability ∝ D(x)²."""
    C = [X[rng.integers(len(X))]]
    d2 = sq_dists(X, np.array(C))[:, 0]
    for _ in range(1, k):
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        d2 = np.minimum(d2, sq_dists(X, C[-1][None])[:, 0])
    return np.array(C)


def init_pp_greedy(X, k, rng, trials=None):
    """Greedy k-means++: draw several D² candidates, keep the one that lowers Σ D² most."""
    trials = trials or 2 + int(np.log(k))
    C = [X[rng.integers(len(X))]]
    d2 = sq_dists(X, np.array(C))[:, 0]
    for _ in range(1, k):
        cand = rng.choice(len(X), trials, p=d2 / d2.sum())
        new_d2 = np.minimum(d2[None, :], sq_dists(X[cand], X))
        best = new_d2.sum(1).argmin()
        C.append(X[cand[best]]); d2 = new_d2[best]
    return np.array(C)


def lloyd(X, C, n_iters=300, tol=1e-6):
    """Assign, update, repeat. Returns centres, labels and inertia."""
    C = C.copy()
    for _ in range(n_iters):
        labels = sq_dists(X, C).argmin(1)
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(len(C))])
        shift = ((new - C) ** 2).sum(); C = new
        if shift <= tol:
            break
    D = sq_dists(X, C); labels = D.argmin(1)
    return C, labels, D[np.arange(len(X)), labels].sum()


class KMeans:
    def __init__(self, k=3, n_iters=300, tol=1e-6, n_init=5, seed=0, init=init_pp_greedy):
        self.k, self.n_iters, self.tol, self.n_init, self.seed, self.init = k, n_iters, tol, n_init, seed, init

    def fit(self, X):
        rng = np.random.default_rng(self.seed); best = None
        for _ in range(self.n_init):
            run = lloyd(X, self.init(X, self.k, rng), self.n_iters, self.tol)
            if best is None or run[2] < best[2]:
                best = run
        self.centers_, self.labels_, self.inertia_ = best
        return self

    def predict(self, X):
        return sq_dists(X, self.centers_).argmin(1)
```

`np.maximum(..., 0)` matters. The expanded formula can give tiny negative numbers from rounding. Those would break the $D^2$ probabilities.

## 7. Using scikit-learn

```python
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

km = make_pipeline(StandardScaler(), KMeans(n_clusters=25, n_init=10, random_state=0)).fit(X)
labels = km[-1].labels_; inertia = km[-1].inertia_
```

| Parameter | Default | Notes |
|---|---|---|
| `n_clusters` | 8 | you must choose it (Day 9) |
| `init` | `"k-means++"` | greedy k-means++, or pass an array of starting centres |
| `n_init` | `"auto"` | 1 run with k-means++, 10 with `init="random"` |
| `algorithm` | `"lloyd"` | `"elkan"` skips distance checks with the triangle inequality |
| `tol` | 1e-4 | relative to the data's variance, not absolute |

**Checked against scikit-learn.** Given the same starting centres (`init=C0, n_init=1, algorithm="lloyd", tol=0`), `lloyd` gives the same labels and inertia:

| Data | Runs with identical labels | Largest relative inertia difference |
|---|---|---|
| 4 blobs, 600 points | 20 / 20 | 3e-16 |
| iris | 20 / 20 | 1e-14 |
| digits | 19 / 20 | 3e-7 |

The digits run that differs is a tie. Digit pixels are whole numbers, so a point can be exactly as far from two centres. scikit-learn centres the data first. Its rounding then broke the tie on one point differently at step 1. The two runs end 2 points apart.

## 8. Evaluation metrics

| Metric | Needs labels? | What it says |
|---|---|---|
| inertia | no | spread inside clusters. Always falls as $k$ grows, so compare only at the same $k$ |
| silhouette | no | how much closer each point is to its own cluster than to the next one (Day 9) |
| adjusted Rand index (ARI) | yes | agreement with known groups; 0 is chance, 1 is perfect |
| clusters found | yes, in a simulation | did every true cluster get a centre? Used in panels 3 and 4 |

**Seeding results.** 1,000 points in 25 well-separated clusters on a 5 × 5 grid. $k = 25$. 500 runs per method, one Lloyd run each.

| Start | Clusters with no centre at the start | After Lloyd | All 25 found | Lloyd iterations |
|---|---|---|---|---|
| random points | 8.9 | 3.6 | 0% | 8.8 |
| k-means++ | 1.7 | 1.2 | 14% | 6.0 |
| greedy k-means++ | 0.07 | 0.05 | 95% | 2.2 |

Lloyd fixes little. Random starts leave 8.9 clusters empty, and Lloyd only brings that to 3.6. A better start also needs fewer iterations.

**Restarts.** If one run succeeds with probability $p$, the best of $n$ runs succeeds with $1 - (1-p)^n$. With $p = 0.14$, 10 k-means++ restarts give 78%. With $p = 0$, no number of random restarts helps here.

## 9. Assumptions and diagnostics

K-means works best when clusters are round, similar in size and spread, and separated.

- **Scale matters.** Distances add up across features, so a feature in large units dominates. Standardise first, unless the units are already comparable.
- **Scaling does not remove noise.** Three clear blobs in 2 features, plus one pure-noise feature with standard deviation 30. ARI against the true groups: −0.002. After standardising: 0.499. The noise still gets a third of the weight. Drop features that carry no structure.
- **Non-round shapes fail.** On two interleaved half-moons, ARI is 0.257. K-means can only draw straight borders.
- **Outliers pull centres.** The mean is not robust. K-medoids or trimming help.
- **Diagnostics:** run several seeds and compare inertia; look at cluster sizes (a tiny cluster is often an outlier group); plot the data in 2-D with PCA (Days 17–18) and colour by cluster.

## 10. When is it the right choice?

| Good fit | Poor fit |
|---|---|
| a fast first look at unlabelled data | elongated, curved or nested shapes (try DBSCAN or spectral clustering) |
| compressing data into $k$ prototypes | clusters of very different sizes or spreads (try a Gaussian mixture) |
| many points; it scales to millions with mini-batches | categorical data (try k-modes) |
| features on a common, meaningful scale | you need a probability of belonging (try a Gaussian mixture) |

## 11. Applications

- **Customer segments:** group users by behaviour, then describe each group.
- **Vector quantisation:** colour reduction in images, codebooks for audio.
- **Bag of visual words:** cluster image patches, then count clusters per image.
- **Approximate nearest-neighbour search:** IVF indexes (FAISS) cluster vectors with k-means and search only the nearest clusters.
- **Initialisation:** starting values for Gaussian mixtures, RBF networks.

## 12. Complexity

| Step | Time | Memory |
|---|---|---|
| one Lloyd iteration | $O(nkd)$ | $O(nk)$ for the distance table, or $O(n)$ in chunks |
| k-means++ seeding | $O(nkd)$ | $O(n)$ |
| greedy seeding | $O(nkd \log k)$ | $O(n \log k)$ |
| prediction | $O(kd)$ per point | $O(kd)$ |

The total is $O(nkd \cdot \text{iterations} \cdot n_\text{init})$. Mini-batch k-means updates centres from small random batches and is much faster on large $n$.

## 13. Interview Q&A

**Q1. Write the k-means objective and the two steps.**
$J = \sum_i \lVert x_i - \mu_{c(i)}\rVert^2$. Assign each point to its nearest centre. Move each centre to the mean of its points.

**Q2. Why does Lloyd's algorithm converge?**
Each step can only lower $J$ or leave it equal. There are finitely many partitions. So it stops after finitely many steps.

**Q3. Does it find the global minimum?**
No. It finds a local minimum. With random starts on 25 clear clusters, it found all 25 in 0 of 500 runs.

**Q4. Why is the update step the mean?**
The mean minimises the sum of squared distances. Set the gradient $-2\sum (x_i - \mu)$ to zero.

**Q5. Explain k-means++.**
Pick each new centre with probability proportional to its squared distance to the nearest chosen centre. Centres spread out. The expected cost is within $O(\log k)$ of the optimum.

**Q6. What does scikit-learn's k-means++ do differently?**
It is greedy. It draws $2 + \lfloor\ln k\rfloor$ candidates at each step and keeps the best. In the grid test, this raised one-run success from 14% to 95%.

**Q7. What do `n_init` restarts buy you?**
A chance $1 - (1-p)^n$ of at least one good run. They help only if a single run has a real chance $p$. Better seeding raises $p$.

**Q8. What happens with an empty cluster?**
Its mean is undefined. Keep the old centre, or move it to a far-away point, as scikit-learn does.

**Q9. Do you need to scale features?**
Usually yes, since distances add across features. But scaling gives every feature equal weight, including noise. Choose features with care.

**Q10. When does k-means fail?**
Non-convex shapes, very unequal sizes or spreads, heavy outliers, and categorical data.

**Q11. How is k-means related to a Gaussian mixture?**
It is the limit of a Gaussian mixture with equal, round covariances $\sigma^2 I$ as $\sigma \to 0$. Soft responsibilities become hard assignments. EM becomes Lloyd's algorithm.

**Q12. How do you choose $k$?**
Elbow in inertia, silhouette, gap statistic, or the downstream use. That is Day 9.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 12.4.1 | k-means, gently, with the local-optimum figure |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 14.3.6 | k-means and its link to mixtures |
| Bishop, *Pattern Recognition and Machine Learning* | Ch. 9.1 | k-means as a limit of EM |
| Arthur & Vassilvitskii (2007), *k-means++: the advantages of careful seeding*, SODA | main theorem | the $8(\ln k + 2)$ bound |
| Lloyd (1982), *Least squares quantization in PCM*, IEEE Trans. Inf. Theory | the algorithm | where Lloyd's algorithm comes from |
| scikit-learn user guide: [K-means](https://scikit-learn.org/stable/modules/clustering.html#k-means) | all | parameters, mini-batch, Elkan |

---

### What's next

**[Day 9 · Choosing k](05b_choosing_k.md):** elbow, silhouette and restarts, plus drills on kNN and naive Bayes.

**[Decision tree (CART) →](06_decision_tree.md)** (Day 10) The first tree.
