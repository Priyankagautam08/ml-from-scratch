# 10b · PCA in practice (Day 18)

[← Day 17 · PCA](10_pca.md) · [Overview](../README.md) · **Next: [Neural networks: forward →](11_mlp.md)**

Day 17 derived PCA. Today it goes to work on 1,797 images of handwritten digits. Four jobs: choose the number of components, compress images, feed a classifier, and find a case where PCA fails.

**On this page:** [Setup](#1-setup) · [How many components](#2-how-many-components) · [Compression](#3-compression-and-noise) · [Before a classifier](#4-before-a-classifier) · [Whitening](#5-whitening) · [A warning](#6-a-warning-pca-never-sees-the-labels) · [Leakage](#7-leakage) · [Plotting](#8-plotting-with-pca) · [Checklist](#9-checklist) · [Drill](#10-drill-pca-from-a-blank-file) · [Interview Q&A](#11-interview-qa) · [Resources](#12-resources)

![PCA in practice overview](figures/pca_in_practice/01_overview.png)

> Drill: `python drill.py start pca` · Figure script: [`posts/make_day18_image.py`](../posts/make_day18_image.py)

---

## 1. Setup

The data is scikit-learn's `load_digits`: 8×8 images, so 64 columns. Every column is a pixel brightness from 0 to 16. They share a unit, so centring is enough and scaling is optional. The PCA class is the one from the [Day 17 guide](10_pca.md#6-core-python-code). Its `inverse_transform` rebuilds the data from the scores.

```python
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
pca = PCA(n_components=21).fit(X)
Z = pca.transform(X)                 # 1797 × 21
X_hat = pca.inverse_transform(Z)     # 1797 × 64 again, slightly blurred
```

## 2. How many components?

There is no single right answer. Common rules disagree on the same data:

| Rule | $k$ on digits |
|---|---|
| 80% of variance | 13 |
| parallel analysis | 16 |
| eigenvalue above 1 (Kaiser), on standardised data | 17 |
| 90% of variance | 21 |
| 95% of variance | 29 |
| 99% of variance | 41 |

**Parallel analysis** asks a sharper question. Shuffle each column on its own, which destroys all correlation. Run PCA on the shuffled data many times. Keep only the components whose variance beats the 95th percentile of the shuffled ones.

```python
def parallel_analysis(X, n_shuffles=50, seed=0):
    rng = np.random.default_rng(seed)
    sd = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1)
    p = X.shape[1]
    real = PCA(p).fit(Z).explained_variance_
    null = [PCA(p).fit(np.column_stack([rng.permutation(c) for c in Z.T])).explained_variance_
            for _ in range(n_shuffles)]
    beats = real > np.percentile(null, 95, axis=0)
    return int(np.argmin(beats)) if not beats.all() else p
```

**Which rule to use?** Let the job decide:

- **Feeding a model:** treat $k$ as a hyperparameter and cross-validate it.
- **Compression:** fix the error you can accept.
- **Plotting:** 2 or 3, and report how much variance they hold.
- **Understanding structure:** parallel analysis.

## 3. Compression and noise

| $k$ | Variance kept | Numbers per image | Typical pixel error (0–16 scale) |
|---|---|---|---|
| 2 | 28.5% | 2 | 3.66 |
| 10 | 73.8% | 10 | 2.22 |
| 21 | 90.3% | 21 | 1.35 |
| 64 | 100% | 64 | 0 |

With 21 numbers, most digits are easy to read (panel 2). The squared rebuilding error equals the variance of the dropped components. In code, both give 116.3697 for $k = 21$.

**PCA can remove noise.** Add random noise with standard deviation 4 to every pixel, then rebuild from $k$ components and compare with the clean image:

| $k$ | 5 | 10 | 15 | 21 | 30 | 64 (no PCA) |
|---|---|---|---|---|---|---|
| error vs the clean image | 3.14 | 2.75 | **2.66** | 2.75 | 3.01 | 4.00 |

The digit lives in a few directions. The noise spreads evenly over all 64. Too few components lose the digit. Too many bring the noise back.

## 4. Before a classifier

Five-fold cross-validation, with PCA refitted inside each fold (panel 3):

| $k$ | 5-nearest neighbours | Logistic regression |
|---|---|---|
| 2 | 62.0% | 59.1% |
| 5 | 92.0% | 82.8% |
| 10 | 97.5% | 91.3% |
| 15 | 98.3% | 93.6% |
| 30 | 98.4% | 94.9% |
| 61 | 98.6% | 94.7% |
| all 64 pixels | 98.6% | |

Fifteen components give nearly everything. The benefit is speed and memory, not accuracy: KNN compares 15 numbers per pair instead of 64. Do not expect PCA to raise accuracy by itself.

## 5. Whitening

Whitening divides each score by its standard deviation, so every component has variance 1:

$$z_{\text{white}} = \Lambda^{-1/2}\, V^\top (x - \mu)$$

```python
Z_white = pca.transform(X) / np.sqrt(pca.explained_variance_)
```

The covariance of `Z_white` is the identity to 3e-15, and it matches scikit-learn's `whiten=True`.

**Does it help?** Here it hurts. KNN accuracy with 61 components falls from 98.6% to 94.8%. Whitening gives the last, noisy components the same voice as the first. Use it when a method needs equal scales, such as independent component analysis, and only after dropping the small components.

## 6. A warning: PCA never sees the labels

Panel 4 is built to fail. Two long, thin, parallel clouds, one per class.

| Component | Share of variance | Accuracy using it alone |
|---|---|---|
| PC1 | 94.5% | 53.5% (a coin flip) |
| PC2 | 5.5% | 100% |

Keep "95% of the variance" with one component and the class is gone. High variance means a lot of spread. It does not mean useful for your question. If labels matter, compare with and without PCA in cross-validation, or use a method that sees the labels, such as LDA or partial least squares.

## 7. Leakage

Fit PCA on the training rows only. On digits the mistake is small: accuracy averaged over 25 folds is 98.5% with PCA inside the folds and 98.6% with PCA fitted on everything. PCA does not use labels, so the leak is mild when rows are many. With few rows and many columns it can be larger. A pipeline avoids the question:

```python
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

pipe = Pipeline([("pca", PCA()), ("knn", KNeighborsClassifier(5))])
search = GridSearchCV(pipe, {"pca__n_components": [5, 10, 15, 20, 30]}, cv=5).fit(X, y)
```

## 8. Plotting with PCA

The first two components of digits hold 28.5% of the variance. Some digits separate in that plot and others overlap. Overlap in two dimensions does **not** mean the classes overlap: with 15 components, KNN is right 98.3% of the time. Always print the variance share next to the plot.

## 9. Checklist

1. Same units? If not, standardise.
2. Fit on training rows only.
3. Choose $k$ by the job, not by habit.
4. Report the variance kept.
5. Compare the final model with and without PCA.
6. Look at the weights of the first components. Is one column dominating?

## 10. Drill: PCA from a blank file

```bash
python drill.py start pca
```

Target: 10 minutes. Say it first: centre, SVD, rows of `Vt`, $S^2 / (n - 1)$, project. The two classic slips are forgetting to centre new data with the **training** mean, and taking columns of `Vt`.

## 11. Interview Q&A

**Q1. How do you choose the number of components?**
By the job. Cross-validate it for a model, set an error limit for compression, use 2 for a plot. Parallel analysis if the question is how much real structure there is.

**Q2. Is 95% of the variance a good default?**
It is a starting point. On digits it keeps 29 components, while 15 already classify almost as well. In panel 4, one component holds about 95% and loses the class.

**Q3. Does PCA improve accuracy?**
Sometimes, by removing noise. More often it keeps accuracy about the same and makes training faster.

**Q4. What is whitening, and when does it hurt?**
Rescaling all scores to variance 1. It hurts when small components are noise, since it makes them as loud as the rest.

**Q5. What is parallel analysis?**
Compare real eigenvalues with those from column-shuffled data. Keep components that beat chance.

**Q6. Does PCA before the train/test split leak?**
Yes, though mildly, since no labels are used. Put it in a pipeline.

**Q7. How does PCA remove noise?**
Signal sits in a few directions. Independent noise spreads over all of them. Dropping the small components drops mostly noise.

**Q8. How would you spot anomalies with PCA?**
Rebuild each row from $k$ components. Rows with a large error do not fit the usual pattern.

**Q9. Does PCA help tree models?**
Rarely. Trees split one column at a time, and PCA mixes the columns. It also hides their meaning.

**Q10. PCA for regression with correlated columns?**
That is principal component regression. It fixes unstable coefficients, but it can drop a direction that predicts $y$. Ridge shrinks the same directions smoothly and is often the safer choice.

**Q11. Your data has 1 million columns and 500 rows. What do you do?**
There are at most 499 components. Use a randomised or truncated solver, and never build the $p \times p$ covariance matrix.

## 12. Resources

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 6.3, 12.2 | PCA before regression; choosing $k$ |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 14.5 | handwritten digits with PCA |
| Horn (1965), *A rationale and test for the number of factors in factor analysis*, Psychometrika | whole paper | the origin of parallel analysis |
| scikit-learn user guide: [Pipelines](https://scikit-learn.org/stable/modules/compose.html) | whole page | PCA without leakage |

---

### What's next

**[Neural networks: forward →](11_mlp.md)** (Day 19) Layers, ReLU, softmax, and why the starting weights matter.
