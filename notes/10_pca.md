# 10 · PCA (Day 17)

[← Day 16 · Kernels and duality](09b_kernels.md) · [Overview](../README.md) · **Next: [PCA in practice →](10b_pca_in_practice.md)**

A table with 100 columns rarely holds 100 separate facts. Columns move together. Principal component analysis (PCA) finds new axes that follow those shared movements. The first axis holds the most variance, the second holds the most of what is left, and so on. Keep the first few and you have a short summary of the table.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-results) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![PCA overview](figures/pca/01_overview.png)

> Code to fill in: [`mlscratch/pca.py`](../mlscratch/pca.py) · Test: `pytest -k pca` · Drill: `python drill.py start pca` · Figure script: [`posts/make_day17_image.py`](../posts/make_day17_image.py)

---

## 1. Intuition

Hold a pencil under a lamp and look at its shadow. Turn it one way and the shadow is a long line. Turn it another way and it is a dot. Same pencil, but one shadow tells you much more. PCA finds the angle with the longest shadow.

In panel 1, one direction holds 92.2% of the variance. Replace each point's two numbers with its position along that line, and little is lost.

## 2. Model

Let $\mu$ be the column means and $V_k$ a matrix whose $k$ columns are unit-length, perpendicular directions:

$$z = V_k^\top (x - \mu) \quad \text{(compress)}, \qquad \hat x = \mu + V_k z \quad \text{(rebuild)}$$

The directions are the **components**. The values $z$ are the **scores**.

## 3. Objective

There are two ways to say it, and they have the same answer:

1. **Keep the most variance:** $\max_{\lVert v \rVert = 1}\ v^\top S v$, where $S = \frac{1}{n-1} X^\top X$ is the covariance matrix of the centred data.
2. **Lose the least in rebuilding:** $\min\ \sum_i \lVert x_i - \hat x_i \rVert^2$.

**Why they agree.** For one point and one direction, Pythagoras gives $\lVert x \rVert^2 = (v^\top x)^2 + \text{error}^2$. The left side does not depend on $v$. So more variance kept means less error left. Panel 2 shows the sum staying flat for every angle.

## 4. Derivation

**The best direction is an eigenvector.** Maximise $v^\top S v$ subject to $v^\top v = 1$, with a Lagrange multiplier $\lambda$:

$$\nabla_v \big[ v^\top S v - \lambda (v^\top v - 1) \big] = 2 S v - 2 \lambda v = 0 \quad \Rightarrow \quad S v = \lambda v$$

So $v$ is an eigenvector. The variance it captures is $v^\top S v = \lambda$. Pick the largest eigenvalue. The next component is the next eigenvector, which is perpendicular because $S$ is symmetric.

**The SVD gives the same thing.** Write the centred data as $X = U \Sigma V^\top$. Then

$$S = \frac{X^\top X}{n - 1} = V\, \frac{\Sigma^2}{n - 1}\, V^\top$$

The columns of $V$ are the components, and $\sigma_j^2 / (n - 1)$ are the variances.

**Share of variance explained:** $\lambda_j / \sum_l \lambda_l$.

## 5. Training / algorithm

```
1. mean = column means;  Xc = X - mean
2. (often) divide each column by its standard deviation
3. U, S, Vt = svd(Xc)
4. components = first k rows of Vt
5. variances  = S^2 / (n - 1)
```

No iterations, no learning rate, no random start.

## 6. Core Python code

```python
import numpy as np

class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        var = S ** 2 / (len(X) - 1)                      # eigenvalues of the covariance matrix
        big = np.abs(Vt).argmax(axis=1)                  # fix the sign: largest entry positive
        Vt = Vt * np.sign(Vt[np.arange(len(Vt)), big])[:, None]
        k = self.n_components
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = var[:k] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_
```

The sign flip is cosmetic. If $v$ is an eigenvector, so is $-v$. Fixing a rule makes results repeatable.

## 7. Using scikit-learn

```python
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pca = make_pipeline(StandardScaler(), PCA(n_components=0.95))   # enough components for 95% of the variance
Z = pca.fit_transform(X_train)
```

| Parameter | Meaning |
|---|---|
| `n_components` | a count, or a fraction of variance such as 0.95 |
| `svd_solver` | `"full"` is the exact SVD; `"covariance_eigh"` is fast for many rows and few columns; `"randomized"` is fast when you need a few components of a wide table |
| `whiten` | rescale every score to variance 1 (Day 18) |

scikit-learn's `PCA` centres the data. It does **not** scale it.

**Checked against scikit-learn** (`svd_solver="full"`) on iris, wine, digits and breast cancer: the same variances, components and signs, and scores that agree to 1e-11 or better.

## 8. Evaluation: results

**Scaling decides the answer (panel 3).** The wine data has 13 columns. Proline has a standard deviation of 314. The next largest is 14.

| | PC1 share of variance | What PC1 is |
|---|---|---|
| raw columns | 99.8% | proline, with weight 0.9998 |
| standardised | 36.2% | a mix of many columns; the largest weight is 0.42 |

99.8% looks like a great result. It only says that one column was measured in large numbers.

**Centring decides it too.** Skip it, and the first direction points from the origin to the mean. On digits, the first direction of the uncentred data is almost exactly the mean image (cosine similarity 0.99998). Its similarity to the true first component is 0.007.

**SVD vs covariance (panel 4).** Build a matrix with known singular values from 1 down to $10^{-12}$, and try to recover them (median error over 20 random matrices).

| True singular value | Error, eigenvalues of $X^\top X$ | Error, SVD of $X$ |
|---|---|---|
| $10^{-2}$ | 1e-13 | 2e-16 |
| $10^{-4}$ | 1e-9 | 3e-14 |
| $10^{-6}$ | 2e-5 | 3e-12 |
| $10^{-8}$ | 18% | 2e-10 |
| $10^{-10}$ | no correct digits | 1e-8 |

Forming $X^\top X$ squares the singular values. $10^{-8}$ becomes $10^{-16}$, which is the rounding error of a 64-bit float. For the few large components most people keep, both routes are fine. The covariance route is also faster on tall tables.

**Metrics:** variance kept, rebuilding error, and the score of the model you feed the components into. The last one matters most. Day 18 tests it.

## 9. Assumptions and diagnostics

- **Linear structure.** PCA finds flat directions. A spiral or a ring needs kernel PCA or a method such as UMAP.
- **Variance is a stand-in for importance.** It is not always true (Day 18, panel 4).
- **Same units, or scale first.** Pixels share a unit, so scaling is optional. Income and age do not.
- **Outliers** have large squares and can drag a component toward themselves. Plot the first two scores and look.
- **Fit on training rows only**, then apply the same mean and components to new rows.

## 10. When is it the right choice?

| Good fit | Poor fit |
|---|---|
| many correlated numeric columns | you need to keep the original columns for explanation |
| a first plot of unknown data | curved structure |
| speeding up a distance-based model | mostly categorical columns: use correspondence analysis |
| removing noise spread over many columns | the signal sits in low-variance directions |

## 11. Applications

- **Genetics:** the first components of genotype data often follow geography and ancestry.
- **Finance:** the first component of stock returns behaves like the overall market.
- **Faces and images:** "eigenfaces" was an early face-recognition method.
- **Monitoring:** a row that PCA rebuilds badly is unusual, which makes a simple anomaly detector.

## 12. Complexity

| Route | Cost |
|---|---|
| full SVD | $O(\min(n p^2,\ n^2 p))$ |
| covariance + eigenvectors | $O(n p^2 + p^3)$ |
| randomised, top $k$ | about $O(n p k)$ |

**Common bugs:** forgetting to centre; centring new data with its own mean; taking columns of `Vt` instead of rows; dividing by $n$ in one place and $n - 1$ in another; comparing signs between libraries.

## 13. Interview Q&A

**Q1. What does PCA do, in one sentence?**
It finds perpendicular directions, ordered by how much variance the data has along them, so a few of them can stand in for all the columns.

**Q2. Why are the components eigenvectors of the covariance matrix?**
Maximise $v^\top S v$ with $\lVert v \rVert = 1$. The Lagrange condition is $S v = \lambda v$, and the variance captured is $\lambda$.

**Q3. Why does maximum variance equal minimum rebuilding error?**
Pythagoras. The squared length of each point splits into the part kept and the part lost, and the total is fixed.

**Q4. Why centre the data?**
Otherwise the first direction mostly points at the mean. It describes where the data is, not how it varies.

**Q5. When do you scale?**
When columns have different units. On raw wine data, PC1 is 99.98% one column.

**Q6. Why use the SVD instead of the covariance matrix?**
Forming $X^\top X$ squares the singular values, so small ones drown in rounding error. The SVD works on $X$ directly.

**Q7. Two libraries return opposite signs. Is that a bug?**
No. $v$ and $-v$ describe the same line. Align the signs before comparing.

**Q8. Are the scores correlated?**
No. On the data PCA was fitted on, their covariance matrix is diagonal.

**Q9. PCA vs t-SNE or UMAP?**
PCA is linear, fast, repeatable, and can map new points and rebuild old ones. t-SNE and UMAP keep close neighbours together for plots. Distances between far-apart clusters in those plots are not reliable.

**Q10. PCA vs linear discriminant analysis (LDA)?**
PCA ignores the labels. LDA uses them to find directions that separate the classes.

**Q11. How many components can there be?**
At most $\min(n - 1, p)$. Centring uses up one degree of freedom.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *Mathematics for Machine Learning*, [mml-book.github.io](https://mml-book.github.io/) (free) | Ch. 10 | both views of PCA, fully derived |
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 12.2 | scaling and variance explained, with examples |
| Shlens (2014), [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100) | whole paper | a gentle path from covariance to SVD |
| Jolliffe & Cadima (2016), *Principal component analysis: a review and recent developments* | whole paper | variants and common mistakes |
| scikit-learn user guide: [PCA](https://scikit-learn.org/stable/modules/decomposition.html#pca) | whole section | solvers and options |

---

### What's next

**[PCA in practice →](10b_pca_in_practice.md)** (Day 18) How many components to keep, whitening, and a case where PCA throws away the answer.
