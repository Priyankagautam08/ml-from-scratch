# 4 · Gaussian Naive Bayes (Day 6)

[← Day 5 · k-nearest neighbours](03_knn.md) · [Overview](../README.md) · **Next: [K-means and k-means++ →](05_kmeans.md)**

A classifier you can fit with one pass over the data. It uses Bayes' rule and one bold assumption: inside a class, the features are independent. The assumption is usually false. The predictions are often fine anyway. The probabilities often are not.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation) · [Algorithm](#5-training--algorithm) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-metrics) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Gaussian Naive Bayes overview](figures/naive_bayes/01_overview.png)

> Code to fill in: [`mlscratch/naive_bayes.py`](../mlscratch/naive_bayes.py) · Test: `pytest -k naive_bayes` · Drill: `python drill.py start naive_bayes` · Figure script: [`posts/make_day06_image.py`](../posts/make_day06_image.py)

---

## 1. Intuition

Logistic regression asks: which side of the line is this point on? Naive Bayes asks: which class would be more likely to **produce** this point?

For each class, describe what its data looks like. Here that is one bell curve per feature. For a new point, score it under each class, weight by how common the class is, and pick the winner. Panel 1 does this with one feature. The curves cross at a mean radius of 15.1, so larger tumours are called malignant.

This makes it a **generative** model. Logistic regression is **discriminative**.

## 2. Model

Bayes' rule:

$$P(c \mid x) = \frac{P(c)\, p(x \mid c)}{\sum_{c'} P(c')\, p(x \mid c')}$$

The **naive** assumption: features are independent given the class.

$$p(x \mid c) = \prod_{j=1}^{d} p(x_j \mid c), \qquad p(x_j \mid c) = \mathcal N(x_j;\ \mu_{cj}, \sigma^2_{cj})$$

The denominator is the same for every class, so the prediction only needs the numerator.

| Variant | Feature type | $p(x_j \mid c)$ |
|---|---|---|
| Gaussian | real numbers | normal |
| Multinomial | counts, such as words | multinomial, with smoothing |
| Bernoulli | present or absent | coin flip |
| Categorical | categories | table of frequencies |

## 3. Objective

Maximise the **joint** likelihood of features and labels:

$$\sum_{i} \Big[\log P(y_i) + \sum_j \log p(x_{ij} \mid y_i)\Big]$$

It splits into separate terms for each class and feature. So every parameter has a closed form, and there is no gradient descent.

## 4. Derivation

**Prior.** Maximising the prior terms subject to $\sum_c P(c) = 1$ gives $\hat P(c) = n_c / n$.

**Mean and variance.** For one class and one feature, the negative log-likelihood is

$$\frac{n_c}{2}\log(2\pi\sigma^2) + \frac{1}{2\sigma^2}\sum_{i: y_i = c}(x_i - \mu)^2$$

Set the derivatives to zero:

$$\hat\mu = \frac{1}{n_c}\sum_{i: y_i = c} x_i, \qquad \hat\sigma^2 = \frac{1}{n_c}\sum_{i: y_i = c}(x_i - \hat\mu)^2$$

Note the $n_c$, not $n_c - 1$. This is the maximum-likelihood variance.

**Log space.** Take logs, so the product becomes a sum:

$$\log P(c \mid x) = \log P(c) - \frac12 \sum_j \Big[\log(2\pi\sigma_{cj}^2) + \frac{(x_j - \mu_{cj})^2}{\sigma_{cj}^2}\Big] + \text{const}$$

Panel 2 shows why. With a density of 0.1 per feature, the plain product becomes exactly 0 at 324 features in double precision. The sum of logs has no problem.

**Boundary shape.** With different variances per class, the boundary is quadratic. With variances shared across classes, the squared terms cancel and the boundary is linear. That version has the same form as logistic regression, fitted in a different way.

## 5. Training / algorithm

1. Count each class to get the priors.
2. Compute each feature's mean and variance within each class.
3. Add a small amount to every variance: $10^{-9}$ times the largest feature variance, as scikit-learn does. Otherwise a constant feature divides by zero.
4. To predict, add the log prior and the log densities, and take the largest.
5. For probabilities, normalise with the **log-sum-exp** trick: subtract the largest log value before exponentiating.

## 6. Core Python code

```python
import numpy as np


class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes, idx = np.unique(y, return_inverse=True)      # labels -> 0..C-1
        counts = np.bincount(idx)
        self.log_prior = np.log(counts / len(X))
        self.mean = np.array([X[idx == c].mean(0) for c in range(len(counts))])
        self.var = np.array([X[idx == c].var(0) for c in range(len(counts))])
        self.var += self.var_smoothing * X.var(0).max()            # avoid division by zero
        return self

    def joint_log_likelihood(self, X):
        """log P(c) + sum_j log N(x_j; mean_cj, var_cj), shape (n, C)."""
        X = np.asarray(X, dtype=float)
        const = self.log_prior - 0.5 * np.log(2 * np.pi * self.var).sum(1)
        d2 = ((X[:, None, :] - self.mean) ** 2 / self.var).sum(2)  # (n, C)
        return const - 0.5 * d2

    def predict_log_proba(self, X):
        j = self.joint_log_likelihood(X)
        top = j.max(1, keepdims=True)                              # log-sum-exp trick
        return j - (top + np.log(np.exp(j - top).sum(1, keepdims=True)))

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes[self.joint_log_likelihood(X).argmax(1)]
```

Checked against scikit-learn's `GaussianNB` on iris, wine and breast cancer. Predictions were identical, and probabilities agreed to about 1e-14.

`(X[:, None, :] - self.mean)` builds an $n \times C \times d$ array. For very large data, loop over classes or process in batches.

## 7. Using scikit-learn

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB

model = GaussianNB().fit(X_train, y_train)
calibrated = CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5).fit(X_train, y_train)
```

| Option or class | Meaning |
|---|---|
| `priors` | set class priors yourself, for example when the training mix is not the real one |
| `var_smoothing` | share of the largest variance added to all variances, default `1e-9` |
| `partial_fit` | update with new batches, with no need to keep old data |
| `MultinomialNB(alpha=1)` | word counts, with Laplace smoothing |
| `ComplementNB` | a multinomial variant for imbalanced text |

## 8. Evaluation metrics

Breast-cancer data, malignant = 1, stratified 70/30 split (`random_state=0`), 171 test tumours:

| Model | Accuracy | ROC-AUC | Log-loss | Brier | Predictions below 1% or above 99% |
|---|---|---|---|---|---|
| Gaussian NB | 0.912 | 0.978 | 0.853 | 0.080 | 94% |
| Gaussian NB, sigmoid-calibrated | 0.912 | 0.978 | 0.273 | 0.075 | 0% |
| Logistic regression (scaled) | 0.953 | 0.992 | 0.107 | 0.033 | 70% |

Read the first row again. The ranking is good (AUC 0.978). The probabilities are poor (log-loss 0.853). Of its 15 wrong predictions, **9 were made with more than 99% confidence**.

If you need the number itself, calibrate it or use another model. [Day 4](02b_classification_metrics.md) covers calibration.

## 9. Assumptions and diagnostics

| Assumption | What breaks it | What to do |
|---|---|---|
| Features independent given the class | correlated features | drop duplicates, use PCA, or use LDA/QDA |
| Each feature is normal within a class | skew, several peaks | log or power transform, binning, kernel densities |
| Training class mix equals the real mix | resampled data | set `priors` |
| No unseen category (discrete variants) | zero counts | Laplace smoothing |

**Correlated features are counted as separate evidence.** Panel 3 uses one feature, mean radius, and repeats it:

| Copies | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| ROC-AUC | 0.942 | 0.942 | 0.942 | 0.942 |
| Log-loss | 0.281 | 0.326 | 0.636 | 1.204 |
| Predictions below 1% or above 99% | 15% | 52% | 86% | 92% |

There is no new information. The ranking does not move. The confidence explodes. The real data has the same problem in a milder form: 23 pairs of the 30 features have correlation above 0.9 in absolute value.

**Scaling.** Gaussian NB does not need it. Each feature has its own mean and variance, so units cancel. On iris and wine, scaled and raw data gave identical predictions. On breast cancer (a split stratified on the original labels, so different rows from section 8), 2 of 171 differed. The smoothing term is tied to the largest variance, so it weighs more on small-scale features in raw data.

## 10. When is it the right choice?

**Good fit:** a fast baseline, very little data, many classes, text (multinomial), streaming updates, low memory.

**Poor fit:** strongly correlated features, when the probabilities matter, or when feature interactions carry the signal.

**Naive Bayes vs logistic regression.** Ng and Jordan (2002) showed that NB can approach its best error with fewer examples, while logistic regression usually ends lower. Panel 4 tests this here:

| Training examples | 10 | 15 | 20 | 50 | 100 | 398 |
|---|---|---|---|---|---|---|
| Gaussian NB accuracy | 0.894 | 0.912 | 0.913 | 0.915 | 0.915 | 0.912 |
| Logistic regression accuracy | 0.897 | 0.911 | 0.920 | 0.939 | 0.947 | 0.953 |

Values are the mean over 100 random subsets, with one fixed test set. NB reaches its plateau after about 15 examples, as the theory suggests. But it is only **level** with logistic regression at 10 to 15 examples and behind after that. The logistic regression here is L2-regularised, which helps it on small data. Test the claim on your own data.

## 11. Applications

- **Spam filtering and text classification** (multinomial).
- **Document tagging** with thousands of labels.
- **Medical triage baselines** that also handle missing features: skip that feature's term.
- **Streaming classification**, through `partial_fit`.

## 12. Complexity

With $n$ examples, $d$ features and $C$ classes:

| Step | Cost |
|---|---|
| Fit | $O(nd)$, one pass |
| Predict one point | $O(Cd)$ |
| Memory | $O(Cd)$: means, variances and priors. No training data is kept |

## 13. Interview Q&A

1. **Why "naive"?** It assumes features are independent given the class.
2. **Why can it classify well when that is false?** The class with the largest score can still be right even when the scores themselves are wrong.
3. **Why log space?** Products of many small densities underflow to 0. Sums of logs do not.
4. **Generative or discriminative?** Generative: it models $p(x \mid c)$ and $P(c)$. You could sample new data from it.
5. **Can a density be above 1?** Yes. Only its integral is 1, so a log density can be positive.
6. **What does Laplace smoothing fix?** One unseen word would make the whole product 0. Adding $\alpha$ to every count prevents it.
7. **Does it need feature scaling?** Gaussian NB does not, apart from a small effect of variance smoothing.
8. **What do duplicated features do?** They count the same evidence twice and make the model overconfident.
9. **When is the boundary linear?** When variances are shared across classes. Otherwise it is quadratic.
10. **How does it relate to LDA and QDA?** Gaussian NB is QDA with diagonal covariances. LDA shares one full covariance across classes.
11. **How do you handle a missing feature at prediction time?** Leave out its term. Independence makes that exact under the model.

## 14. Resources and books

| Resource | Read | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 4.4 | LDA, QDA and naive Bayes side by side |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 6.6.3 | the naive Bayes classifier |
| Ng & Jordan (2002), *On discriminative vs. generative classifiers* | main result | NB against logistic regression |
| Domingos & Pazzani (1997), *On the optimality of the simple Bayesian classifier* | introduction | why it works when the assumption fails |
| scikit-learn user guide: [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) | all variants | which class to use |

---

### What's next

**[Day 7 · Project 1 and drills](project1_credit_default.md):** a credit-default mini-project with linear, logistic, kNN and naive Bayes.

**[K-means and k-means++ →](05_kmeans.md)** (Day 8) The first unsupervised algorithm.
