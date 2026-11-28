# 2 · Logistic regression (Day 3)

[← Day 2 · Ridge & lasso](01b_ridge_lasso.md) · [Overview](../README.md) · **Next: [Classification metrics →](02b_classification_metrics.md)**

The baseline for classification. It is linear regression's score, passed through a sigmoid so the output is a probability. Most of the ideas carry over directly to neural networks: a linear layer, a non-linearity, cross-entropy loss and the gradient $(p - y)$.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation) · [Training](#5-training) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-metrics) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Logistic regression overview](figures/logistic_regression/01_overview.png)

> Code to fill in: [`mlscratch/logistic_regression.py`](../mlscratch/logistic_regression.py) · Test: `pytest -k logistic_regression` · Drill: `python drill.py start logistic_regression`

---

## 1. Intuition

We want to predict a yes/no outcome: fraud or not, spam or not, malignant or benign.

Linear regression gives a score $z = w \cdot x + b$ that can be any number. That is not a probability. So we squash it with the **sigmoid**, which maps any number to $(0, 1)$:
- a large positive score → probability close to 1;
- a large negative score → close to 0;
- a score of 0 → exactly 0.5.

The model is still linear where it matters. The **decision boundary** $p = 0.5$ is the hyperplane $w \cdot x + b = 0$ (panel 3 in the figure).

## 2. Model

$$p(y = 1 \mid x) = \sigma(w^\top x + b), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

Useful facts about the sigmoid:
- $1 - \sigma(z) = \sigma(-z)$.
- $\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$. This is why the gradient comes out so clean.
- **Log-odds view.** $\log \frac{p}{1-p} = w^\top x + b$. Each weight $w_j$ is the change in log-odds for a one-unit increase in $x_j$. So $e^{w_j}$ is an **odds ratio**. This is why logistic regression is easy to explain in banking and medicine.

## 3. Objective

Treat each label as a coin flip with probability $p_i$. The likelihood of the data is $\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$. Taking the negative log and averaging gives the **binary cross-entropy** (log-loss):

$$L(w, b) = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i \log p_i + (1 - y_i)\log(1 - p_i)\Big] + \frac{\lambda}{2}\lVert w\rVert^2$$

**Why not squared error?** Panel 2 of the figure shows it:
- Log-loss punishes a confident wrong answer heavily ($-\log p \to \infty$ as $p \to 0$). Squared error caps the penalty at 1.
- Log-loss with a sigmoid is **convex** in $w$, so gradient descent finds the global minimum. Squared error with a sigmoid is not convex, and its gradient vanishes when the model is confidently wrong.

## 4. Derivation

For one example, with $z = w^\top x + b$ and $p = \sigma(z)$:

$$\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p}, \qquad \frac{\partial p}{\partial z} = p(1-p)$$

Multiply them (chain rule):

$$\frac{\partial \ell}{\partial z} = -y(1-p) + (1-y)p = p - y$$

Then $\frac{\partial z}{\partial w} = x$ and $\frac{\partial z}{\partial b} = 1$. Averaging over the data and adding the L2 term:

$$\nabla_w L = \frac{1}{n}X^\top(p - y) + \lambda w, \qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i)$$

This has **the same form as linear regression's gradient**, with the prediction $p$ in place of $\hat y$. Softmax regression and the output layer of a neural network give the same $(p - y)$ form.

**Second derivative (for Newton's method).** The Hessian is $H = \frac{1}{n}X^\top S X$ with $S = \mathrm{diag}(p_i(1-p_i))$. $H$ is positive semidefinite, which proves convexity. Newton's method on this objective is called **IRLS** (iteratively reweighted least squares).

**There is no closed form.** Setting the gradient to zero gives equations that are non-linear in $w$, so we iterate.

## 5. Training

Batch gradient descent:
1. Start with $w = 0$, $b = 0$. Every prediction is 0.5 and the loss is $\ln 2 \approx 0.693$ (panel 4).
2. Repeat: compute $p = \sigma(Xw + b)$, then the gradients above, then $w \leftarrow w - \eta\,\nabla_w L$ and $b \leftarrow b - \eta\,\partial_b L$.
3. Stop after a fixed number of steps or when the loss stops improving.

Practical points:
- **Standardise the features.** Gradient descent converges much faster, and the L2 penalty is fair.
- **Use a numerically stable sigmoid.** `1 / (1 + np.exp(-z))` overflows for very negative `z`. Branch on the sign (code below) or use `scipy.special.expit`.
- **Clip or add a small epsilon inside the log** when computing the loss: `np.log(p + 1e-12)`.
- **Perfectly separable data:** without regularisation the weights grow forever, because a steeper sigmoid always lowers the loss. L2 regularisation fixes this.

## 6. Core Python code

This matches scikit-learn's `LogisticRegression` to about $10^{-6}$ in every coefficient on the breast-cancer data (with $\lambda = 0.01$, which is scikit-learn's `C = 1 / (n·λ)`).

```python
import numpy as np

def sigmoid(z):
    """Stable sigmoid: never calls exp on a large positive number."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_logistic(X, y, lr=0.1, n_iters=5000, l2=0.0):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(n_iters):
        p = sigmoid(X @ w + b)                 # forward pass: probabilities
        grad_w = X.T @ (p - y) / n + l2 * w    # (p - y) x, plus weight decay
        grad_b = np.mean(p - y)                # never regularise the bias
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def log_loss(y, p, eps=1e-12):
    return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))


def predict(X, w, b, threshold=0.5):
    return (sigmoid(X @ w + b) >= threshold).astype(int)
```

**Your drill:** put this logic into the `LogisticRegression` class in [`mlscratch/logistic_regression.py`](../mlscratch/logistic_regression.py) from memory, then run `pytest -k logistic_regression`.

**Multiclass (softmax regression).** Replace the sigmoid with $\mathrm{softmax}(z)_k = e^{z_k}/\sum_j e^{z_j}$ and use one-hot labels $Y$. The gradient is again $\frac{1}{n}X^\top(P - Y)$. Subtract `z.max(axis=1, keepdims=True)` before `exp` for stability.

## 7. Using scikit-learn

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X_tr, y_tr)
proba = clf.predict_proba(X_te)[:, 1]          # probabilities, not just labels
print("accuracy:", clf.score(X_te, y_te))
```

| Parameter | Meaning | Tip |
|---|---|---|
| `C` | **inverse** of regularisation strength ($C = 1/(n\lambda)$) | smaller C = stronger penalty; search on a log scale |
| `penalty` | `"l2"` (default), `"l1"`, `"elasticnet"`, `None` | `"l1"` needs `solver="liblinear"` or `"saga"` |
| `solver` | `lbfgs` (default), `liblinear`, `saga`, `newton-cg`… | `saga` for large data or elastic net |
| `class_weight` | `"balanced"` reweights rare classes | use for fraud-style imbalance |
| `max_iter` | iteration cap | raise it if you see a ConvergenceWarning |
| `multi_class` behaviour | multinomial (softmax) for 3+ classes | it is automatic with `lbfgs` |

`LogisticRegressionCV` picks `C` by cross-validation.

## 8. Evaluation metrics

Breast-cancer data: 569 tumours, 30 features, 63% benign, stratified 75/25 split.

| Model | Test accuracy | Test log-loss | Test ROC-AUC |
|---|---|---|---|
| From scratch, no penalty, 1000 GD steps | 96.5% | – | 0.995 |
| From scratch, $\lambda = 0.01$ | 95.1% | 0.099 | 0.994 |
| scikit-learn, same penalty ($C = 1/(n\lambda)$) | 95.1% | 0.099 | 0.994 |
| scikit-learn default ($C = 1$) | 95.8% | 0.086 | 0.995 |

Metrics to know ([Day 4](02b_classification_metrics.md) covers them in depth):
- **Log-loss** scores the probabilities themselves. Lower is better. A model predicting 0.5 everywhere scores 0.693.
- **ROC-AUC**: the probability that a random positive gets a higher score than a random negative. It does not depend on the threshold.
- **Precision, recall, F1** depend on the threshold. The default 0.5 is rarely the best choice for imbalanced data.
- **Calibration**: logistic regression's probabilities are usually well calibrated, unlike many tree models and SVMs.

## 9. Assumptions and diagnostics

| Assumption | If it fails | Check | Fix |
|---|---|---|---|
| Log-odds are linear in the features | underfits curved boundaries | binned plots of log-odds vs each feature | add polynomial/spline features, interactions, or use trees |
| Observations are independent | standard errors are wrong | study design (repeated customers, time series) | grouped CV, mixed models |
| No strong multicollinearity | unstable, unreadable coefficients | VIF, correlation matrix | L2 penalty, drop or combine features |
| Not perfectly separable | weights explode, warnings | huge coefficients, loss → 0 | L2 penalty |
| Enough events per feature | overfitting | rule of thumb: about 10+ minority cases per feature | regularise, fewer features |

No assumption about normal errors or equal variance: those belong to linear regression.

## 10. When is it the right choice?

Use logistic regression when:
- you need **probabilities** and **explainable** coefficients (credit scoring, medicine, regulated settings);
- the data is high-dimensional and sparse, such as bag-of-words text;
- you need a fast, strong **baseline** before trying trees or neural networks;
- you need a model that is cheap to train, deploy and monitor.

Look elsewhere when:
- the boundary is clearly non-linear and you can't engineer features → trees, boosting, kernels, neural networks;
- feature interactions dominate → gradient boosting;
- you have images, audio or raw text → deep learning.

## 11. Applications

- **Credit scoring and default prediction**: scorecards are built on logistic regression because each coefficient maps to points.
- **Fraud detection baselines** and alert scoring in banks.
- **Medicine**: disease risk from patient features (this page's breast-cancer example).
- **Marketing**: click-through and churn prediction.
- **Text**: spam filtering and sentiment on TF-IDF features.
- **Inside deep learning**: the last layer of a binary classifier is a logistic regression on learned features.

## 12. Complexity

| | Cost |
|---|---|
| One gradient step | $O(nd)$ |
| Full training (gradient descent) | $O(nd \cdot T)$ for $T$ iterations |
| Newton / IRLS step | $O(nd^2 + d^3)$: fast convergence, fine for small $d$ |
| Prediction | $O(d)$ per example |
| Memory | $O(d)$ for the model |

Common bugs:
- forgetting to standardise, so gradient descent crawls;
- an unstable sigmoid, giving `overflow` warnings and `nan` loss;
- `log(0)` in the loss;
- labels in $\{-1, +1\}$ instead of $\{0, 1\}$;
- regularising the bias;
- reporting accuracy on imbalanced data.

## 13. Interview Q&A

1. **Why is it called regression if it classifies?** It is a regression on the log-odds. Classification only happens when you apply a threshold.
2. **Derive the gradient.** $\partial\ell/\partial z = p - y$ from the chain rule with $\sigma' = \sigma(1-\sigma)$, so $\nabla_w L = \frac{1}{n}X^\top(p - y)$.
3. **Why cross-entropy instead of MSE?** It is the maximum-likelihood loss for Bernoulli labels, it is convex with a sigmoid, and its gradient does not vanish when the model is confidently wrong.
4. **Is the loss convex? Why does it matter?** Yes: the Hessian $X^\top S X$ is positive semidefinite. So there is one global minimum and gradient descent finds it.
5. **What happens on perfectly separable data?** The unregularised weights diverge to infinity. Add an L2 penalty or stop early.
6. **How do you interpret a coefficient?** A one-unit increase in $x_j$ multiplies the odds by $e^{w_j}$, holding other features fixed.
7. **How do you handle class imbalance?** Class weights, threshold tuning on a validation set, resampling only the training split, and judging the model by PR-AUC or recall at a fixed false-positive rate.
8. **How do you extend it to more than two classes?** Softmax regression (multinomial), or one-vs-rest. The gradient stays $X^\top(P - Y)/n$.
9. **Logistic regression vs linear SVM?** Both give linear boundaries. Logistic uses log-loss and gives probabilities. The SVM uses hinge loss, depends only on the support vectors and has no natural probabilities.
10. **What is `C` in scikit-learn?** The inverse of the regularisation strength. Small `C` means a strong penalty.

## 14. Resources and books

| Resource | Read | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 4.3 Logistic regression | intuition, odds ratios, Python lab |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 4.4 | IRLS / Newton's method, L1-penalised logistic regression |
| Bishop, *Pattern Recognition and Machine Learning* | Ch. 4.3 | the probabilistic view, softmax, the Hessian |
| Stanford CS229 notes | "Supervised learning", Part II | the derivation of the gradient and Newton's method |
| Andrew Ng, *Machine Learning Specialization* (Coursera) | Week 3 | the gentlest walk-through of cost and gradient |
| scikit-learn user guide: [Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression) | solvers and penalties | which solver supports which penalty |
| StatQuest (YouTube) | "Logistic Regression" series | odds, log-odds and maximum likelihood, visually |

---

### What's next

**[Day 4 · Classification metrics](02b_classification_metrics.md):** confusion matrix, precision and recall, F1, ROC-AUC vs PR-AUC, log-loss and choosing a threshold.

**[3 · k-nearest neighbours →](03_knn.md)** A completely different idea: no training at all, just distances to stored examples.
