# Day 2 · Ridge & lasso (regularised linear regression)

[← Linear regression](01_linear_regression.md) · [Overview](../README.md) · **Next: [Logistic regression →](02_logistic_regression.md)**

Same linear model as Day 1, with one extra term in the loss. That term controls how big the weights can get. Ridge (L2) shrinks every weight a little. Lasso (L1) sets some weights to exactly zero, so it also selects features.

**On this page:** [Intuition](#1-intuition) · [Objectives](#2-objectives) · [Geometry](#3-why-lasso-gives-exact-zeros) · [Derivation](#4-derivation) · [Core Python code](#5-core-python-code) · [scikit-learn](#6-using-scikit-learn) · [Results on real data](#7-results-on-the-diabetes-data) · [Choosing alpha](#8-choosing-alpha) · [When to use which](#9-when-to-use-which) · [Interview Q&A](#10-interview-qa) · [Day 2 checklist](#11-day-2-checklist) · [Resources](#12-resources)

![Ridge vs lasso: geometry and coefficient paths](figures/ridge_lasso/01_geometry_and_paths.png)

---

## 1. Intuition

Plain least squares fits the training data as closely as it can. With many features, or features that move together, the weights can become huge and unstable. A tiny change in the data then flips them around. That is overfitting.

Regularisation adds a price for large weights. The model now balances two things: fit the data, and keep the weights small.

- **Ridge** charges the *square* of each weight. Big weights are expensive, small ones are almost free. So it shrinks everything, but nothing reaches zero.
- **Lasso** charges the *absolute value*. Even a small weight costs the same per unit. So the cheapest move is often to switch a weak feature off completely.

## 2. Objectives

With $n$ rows, weights $w$ and bias $b$:

$$\text{Ridge:}\quad \min_{w,b}\ \lVert y - Xw - b\rVert^2 + \alpha \lVert w\rVert_2^2$$

$$\text{Lasso:}\quad \min_{w,b}\ \frac{1}{2n}\lVert y - Xw - b\rVert^2 + \alpha \lVert w\rVert_1$$

$$\text{Elastic net:}\quad \min_{w,b}\ \frac{1}{2n}\lVert y - Xw - b\rVert^2 + \alpha\Big(\rho\lVert w\rVert_1 + \tfrac{1-\rho}{2}\lVert w\rVert_2^2\Big)$$

These are exactly the forms scikit-learn uses, so `alpha` here means the same as `Ridge(alpha=...)` and `Lasso(alpha=...)`. Note the different scaling: lasso divides the squared error by $2n$, ridge does not.

Two rules that always apply:
1. **Standardise the features first.** The penalty treats all weights equally, so a feature measured in large units would be unfairly cheap to use.
2. **Never penalise the bias.** The bias only shifts the prediction level. Centre $X$ and $y$, fit $w$, then set $b = \bar y - \bar x^\top w$.

## 3. Why lasso gives exact zeros

Write the penalty as a constraint: minimise the loss while $\lVert w\rVert \le t$.

- The L2 constraint $w_1^2 + w_2^2 \le t$ is a **circle**.
- The L1 constraint $|w_1| + |w_2| \le t$ is a **diamond**, with corners on the axes.

The solution is where the loss contours (ellipses around the least-squares point) first touch the constraint region. A circle has no corners, so the touching point is almost never on an axis. A diamond's corners stick out, so the ellipse usually hits a corner first. At a corner one weight is exactly 0.

The left panel of the figure is computed, not sketched: the dashed contours are the exact levels where the loss touches each region.

**Bayesian view.** Ridge is the MAP estimate with a Gaussian prior on $w$. Lasso is the MAP estimate with a Laplace prior, which has a sharp peak at 0.

## 4. Derivation

**Ridge has a closed form.** With centred $X$ and $y$, set the gradient of $\lVert y - Xw\rVert^2 + \alpha\lVert w\rVert^2$ to zero:

$$-2X^\top(y - Xw) + 2\alpha w = 0 \quad\Rightarrow\quad (X^\top X + \alpha I)\,w = X^\top y$$

Adding $\alpha I$ makes the matrix invertible even when features are perfectly correlated or $d > n$. That is the numerical reason ridge fixes multicollinearity.

In terms of the SVD $X = U\Sigma V^\top$, ridge multiplies each direction by $\frac{\sigma_j^2}{\sigma_j^2 + \alpha}$. Directions with small singular values (the unstable ones) are shrunk the most.

**Lasso has no closed form**, because $|w_j|$ is not differentiable at 0. We solve it one coordinate at a time. Fix all weights except $w_j$, and let $r$ be the residual without feature $j$. The one-dimensional problem is solved by **soft thresholding**:

$$\rho_j = \frac{1}{n} x_j^\top r, \qquad w_j = \frac{S(\rho_j, \alpha)}{\frac{1}{n}\lVert x_j\rVert^2}, \qquad S(z, \alpha) = \operatorname{sign}(z)\max(|z| - \alpha, 0)$$

If feature $j$'s correlation with the residual is smaller than $\alpha$, its weight becomes exactly 0. That is feature selection in one line. Loop over all features until the weights stop changing. This is what scikit-learn's `Lasso` does.

## 5. Core Python code

Both functions below match scikit-learn to about $10^{-8}$ on the diabetes data (checked for α = 0.1, 1 and 10).

```python
import numpy as np

def ridge_fit(X, y, alpha):
    """Closed form on centred data. The bias is not penalised."""
    x_mean, y_mean = X.mean(0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    d = X.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ yc)   # never np.linalg.inv
    b = y_mean - x_mean @ w
    return w, b


def soft_threshold(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def lasso_fit(X, y, alpha, n_iters=1000, tol=1e-8):
    """Coordinate descent for (1/2n)||y - Xw - b||^2 + alpha * ||w||_1."""
    n, d = X.shape
    x_mean, y_mean = X.mean(0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    w = np.zeros(d)
    col_sq = (Xc ** 2).sum(0) / n
    r = yc.copy()                                 # residual for w = 0
    for _ in range(n_iters):
        w_old = w.copy()
        for j in range(d):
            r += Xc[:, j] * w[j]                  # take feature j out of the fit
            rho = Xc[:, j] @ r / n                # how much it still explains
            w[j] = soft_threshold(rho, alpha) / col_sq[j]
            r -= Xc[:, j] * w[j]                  # put it back with the new weight
        if np.max(np.abs(w - w_old)) < tol:
            break
    b = y_mean - x_mean @ w
    return w, b
```

In this repo, ridge is already built into Day 1's model: `LinearRegression(l2=...)` in [`mlscratch/linear_regression.py`](../mlscratch/linear_regression.py). Its loss uses $\frac{1}{2n}$ scaling, so scikit-learn's `alpha` equals $n \cdot$ `l2`. The tests check exactly that.

**Gradient-descent version of ridge.** Add $\alpha w$ (in the $\frac{1}{2n}$ scaling, `l2 * w`) to the gradient of $w$ only, never to the bias. This is called *weight decay*.

## 6. Using scikit-learn

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LassoCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1, 10, 100, 1000])).fit(X_tr, y_tr)
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X_tr, y_tr)

print("ridge alpha:", ridge[-1].alpha_, "test R²:", ridge.score(X_te, y_te))
print("lasso alpha:", lasso[-1].alpha_, "test R²:", lasso.score(X_te, y_te))
print("features kept by lasso:", (lasso[-1].coef_ != 0).sum())
```

| Parameter | Meaning | Tip |
|---|---|---|
| `alpha` | penalty strength | 0 = plain OLS; search on a log scale |
| `fit_intercept` | learn the bias (not penalised) | keep `True` |
| `l1_ratio` (ElasticNet) | mix: 1 = lasso, 0 = ridge | 0.5 is a good start |
| `max_iter`, `tol` (Lasso) | coordinate-descent stopping | raise `max_iter` if you see a convergence warning |
| `solver` (Ridge) | `auto`, `cholesky`, `svd`, `sag`… | `auto` is fine; `sag`/`saga` for very large n |
| `positive` | force weights ≥ 0 | useful when the sign is known |

Always put `StandardScaler` inside the pipeline, so the scaling is learned on training folds only.

## 7. Results on the diabetes data

442 patients, 10 standardised features, 75/25 train/test split (`random_state=0`).

| Model | α | Test R² | Features used |
|---|---|---|---|
| OLS | – | 0.359 | 10 |
| Ridge | 1 | 0.358 | 10 |
| Ridge | 100 | **0.379** | 10 |
| Ridge | 1000 | 0.296 | 10 |
| Lasso | 1 | 0.356 | 8 |
| Lasso | 3 | 0.354 | 6 |
| Lasso | 10 | 0.332 | **4** (bmi, bp, s3, s5) |
| Lasso | 30 | 0.217 | 2 |

What this shows:
- A moderate ridge penalty *beats* plain OLS on test data. That is the bias–variance trade-off in action.
- Lasso at α = 10 keeps only 4 of 10 features and loses little accuracy. A simpler model is easier to explain.
- Too much penalty (ridge 1000, lasso 30) underfits. Both scores drop.

## 8. Choosing alpha

- Search on a **log scale** (0.001 … 1000). The effect is multiplicative.
- Use **cross-validation**: `RidgeCV` (fast, uses leave-one-out by default) or `LassoCV`.
- Plot the **coefficient path** (the figure above) to see which features survive as α grows.
- The "one-standard-error rule": choose the largest α whose CV error is within one standard error of the best. It gives a simpler model with almost the same accuracy.

## 9. When to use which

| Situation | Use |
|---|---|
| Many correlated features, you want to keep them all | **Ridge** |
| Many features, you think only a few matter, you want a sparse, explainable model | **Lasso** |
| Groups of correlated features *and* you want selection | **Elastic net** (lasso alone picks one feature from a group at random) |
| More features than rows ($d > n$) | Ridge or elastic net (lasso keeps at most $n$ features) |
| Few features, lots of data | Plain OLS is usually fine |

The same idea appears everywhere later: `C` in logistic regression and SVMs (C = 1/α), weight decay in neural networks, and `reg_lambda` / `reg_alpha` in XGBoost.

## 10. Interview Q&A

1. **Why does L1 give sparse solutions and L2 doesn't?** Geometry: the L1 ball has corners on the axes, so the loss contours touch it there. Algebra: soft thresholding sets a weight to exactly 0 when its correlation with the residual is below α. The L2 gradient $2\alpha w$ shrinks toward 0 but vanishes as $w \to 0$, so it never gets there.
2. **Why must you scale features before regularising?** The penalty is on the raw weight size. A feature in large units needs a small weight and is barely penalised, while a feature in small units is punished heavily. Scaling makes the penalty fair.
3. **Why not penalise the intercept?** It would pull predictions toward 0 for no reason. The model would depend on where the origin of $y$ is.
4. **How does ridge help with multicollinearity?** $X^\top X$ is near-singular when features are correlated. Adding $\alpha I$ raises every eigenvalue by α, so the solve is stable and the weights stop swinging.
5. **What happens as α → 0 and α → ∞?** α → 0 gives OLS. α → ∞ pushes all weights to 0, so the model predicts the mean $\bar y$.
6. **Two features are perfectly correlated. What do ridge and lasso do?** Ridge splits the weight equally between them. Lasso picks one somewhat arbitrarily and zeros the other. Elastic net behaves like ridge here, sharing the weight.
7. **Is lasso feature selection reliable?** Not fully. With correlated features the chosen set can change between bootstrap samples. Check stability, or use elastic net.
8. **What is the Bayesian interpretation?** Ridge = Gaussian prior on weights. Lasso = Laplace prior. α is related to the prior's precision.

## 11. Day 2 checklist

- [ ] Re-derive the ridge closed form $(X^\top X + \alpha I)^{-1}X^\top y$ on paper (10 min).
- [ ] Derive the soft-threshold update for one lasso coordinate (10 min).
- [ ] Code `ridge_fit` and `lasso_fit` from a blank file and compare with scikit-learn (25 min).
- [ ] Run `pytest -k linear_regression` (the ridge test checks `alpha = n · l2`).
- [ ] Plot the coefficient paths and read the residual plots from Day 1 with a penalty added.
- [ ] **First timed drill:** `python drill.py start linear_regression`, 25 minutes, then `python drill.py check`.
- [ ] Answer the 8 interview questions above out loud.

## 12. Resources

| Resource | Read | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 6.2 Shrinkage methods | the clearest explanation of the geometry and of choosing λ |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 3.4 | SVD view of ridge, lasso paths, LARS |
| Tibshirani (1996), "Regression Shrinkage and Selection via the Lasso" | the original paper | short and readable |
| Friedman, Hastie & Tibshirani (2010), "Regularization Paths for GLMs via Coordinate Descent" | Sections 1–2 | the algorithm behind scikit-learn's `Lasso` |
| scikit-learn user guide: [Linear models](https://scikit-learn.org/stable/modules/linear_model.html) | Ridge, Lasso, Elastic-Net | parameter details and examples |
| StatQuest (YouTube) | "Ridge Regression", "Lasso Regression", "Elastic Net" | quick visual intuition |

---

### What's next

**[Day 3 · Logistic regression →](02_logistic_regression.md)** Same linear model, squashed through a sigmoid to predict probabilities. Regularisation carries over directly: scikit-learn's `LogisticRegression` uses an L2 penalty by default, with `C = 1/α`.
