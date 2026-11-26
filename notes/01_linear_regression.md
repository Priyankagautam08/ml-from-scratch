# 1 · Linear regression

[← Back to overview](../README.md) · **Next: [Logistic regression →](02_logistic_regression.md)**

The baseline of all supervised learning. If you understand linear regression deeply (the loss, the gradient, the closed form, the assumptions and the metrics), most other models are variations on these ideas.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation) · [Gradient descent](#5-gradient-descent) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation metrics](#8-evaluation-metrics) · [Assumptions and diagnostics](#9-assumptions-and-residual-diagnostics) · [When to use it](#10-when-is-linear-regression-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

---

## 1. Intuition

Draw the straight line (in many dimensions, a hyperplane) that passes as close as possible to all points, where "close" means the **sum of squared vertical errors** (residuals) is as small as possible.

![Linear regression concept](figures/linear_regression/01_concept.png)

- **Slope $w$:** how much the prediction changes when the feature increases by one unit, holding the other features fixed.
- **Intercept $b$:** the prediction when all features are 0.
- **Residual $r_i = y_i - \hat{y}_i$:** what the model gets wrong for point $i$.

## 2. Model

Simple (one feature) and multiple (many features):

$$\hat{y} = w x + b \qquad\qquad \hat{y} = Xw + b, \quad X \in \mathbb{R}^{n \times d},\; w \in \mathbb{R}^{d},\; b \in \mathbb{R}$$

"Linear" means linear **in the parameters**. You can still model curves by adding features such as $x^2$ or $\log x$ (polynomial or basis regression).

## 3. Objective

Mean squared error, optionally with an L2 (ridge) penalty:

$$L(w,b) = \frac{1}{2n}\sum_{i=1}^{n}\left(\hat{y}_i - y_i\right)^2 + \frac{\lambda}{2}\lVert w\rVert^2 = \frac{1}{2n}\lVert Xw + b - y\rVert^2 + \frac{\lambda}{2}\lVert w\rVert^2$$

The $\tfrac12$ only makes the derivative cleaner. Squared error is convex, so there is exactly **one** minimum.

## 4. Derivation

Let the residual vector be $r = Xw + b - y$.

**Gradient**

$$\frac{\partial L}{\partial w} = \frac{1}{n}X^\top r + \lambda w \qquad\qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i r_i$$

**Closed form (normal equations).** Absorb the bias with a column of ones: $\tilde{X} = [\mathbf{1}, X]$, $\theta = [b, w]$. Setting the gradient to zero:

$$\left(\tilde{X}^\top \tilde{X} + n\lambda R\right)\theta = \tilde{X}^\top y$$

$R$ is the identity matrix with $R_{00} = 0$, so the bias is not penalised. With $\lambda = 0$ this becomes the classic $\theta = (\tilde{X}^\top\tilde{X})^{-1}\tilde{X}^\top y$, but **solve** the system instead of inverting: it is faster and numerically safer.

**Why squared error? The probabilistic view.** Assume $y = Xw + b + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, \sigma^2)$. The log-likelihood is $-\frac{1}{2\sigma^2}\lVert y - Xw - b\rVert^2 + \text{const}$, so **maximum likelihood = least squares**. A Gaussian prior on $w$ turns this into ridge regression; a Laplace prior gives lasso.

**Link to scikit-learn's `Ridge`.** Multiply $L$ by $2n$: $\lVert r\rVert^2 + n\lambda\lVert w\rVert^2$. So scikit-learn's `alpha` equals $n\lambda$. The tests in this repo check exactly this.

## 5. Gradient descent

When $n$ or $d$ is large, or the loss has no closed form, take small steps downhill:

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$

![Gradient descent on the loss surface](figures/linear_regression/02_gradient_descent.png)

- **Scale features first** (zero mean, unit variance). Otherwise the bowl is a long thin valley and gradient descent zig-zags.
- If the learning rate $\eta$ is **too large**, the loss explodes; if it is **too small**, progress is slow. Watch the loss curve.
- **Variants:** *batch* gradient descent uses all $n$ rows per step; *stochastic* (SGD) uses 1 row; *mini-batch* uses $B$ rows, which is what deep learning uses.

## 6. Core Python code

**The core maths as a plain loop.** This is what you write on a whiteboard first:

```python
import numpy as np

def fit_linear_regression(X, y, lr=0.1, epochs=1000):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for epoch in range(epochs):
        y_hat = X @ w + b              # 1. predict
        r = y_hat - y                  # 2. residuals
        grad_w = X.T @ r / n           # 3. gradients of (1/2n)·Σ r²
        grad_b = r.mean()
        w -= lr * grad_w               # 4. step downhill
        b -= lr * grad_b
    return w, b
```

**Stochastic gradient descent: one sample at a time.** Interviewers like this version because every line maps to the maths:

```python
def fit_sgd(X, y, lr=0.01, epochs=20, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for epoch in range(epochs):
        for i in rng.permutation(n):           # shuffle every epoch
            r_i = X[i] @ w + b - y[i]          # residual of one sample
            w -= lr * r_i * X[i]               # gradient of ½ r_i² w.r.t. w
            b -= lr * r_i
    return w, b
```

**Closed form in three lines:**

```python
X1 = np.hstack([np.ones((len(X), 1)), X])     # add bias column
theta = np.linalg.solve(X1.T @ X1, X1.T @ y)   # never np.linalg.inv
b, w = theta[0], theta[1:]
```

The full, tested class (closed form, gradient descent and L2) is in [`mlscratch/linear_regression.py`](../mlscratch/linear_regression.py).

## 7. Using scikit-learn

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

ols = LinearRegression().fit(X_train, y_train)
print(ols.coef_, ols.intercept_)

ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X_train, y_train)   # scale before regularising
print("R² on test:", ridge.score(X_test, y_test))
```

![scikit-learn parameters for linear models](figures/linear_regression/05_sklearn_parameters.png)

| Use | When |
|---|---|
| `LinearRegression` | few features, little collinearity, you want plain least squares |
| `Ridge` | many or correlated features; you want to keep all of them but shrink |
| `Lasso` | you want automatic feature selection (some coefficients become exactly 0) |
| `ElasticNet` | correlated features **and** you want sparsity |
| `SGDRegressor` | millions of rows or streaming data |
| `HuberRegressor` | outliers in the target |
| `RidgeCV` / `LassoCV` | choose `alpha` by cross-validation |

## 8. Evaluation metrics

![Predicted vs actual with metrics](figures/linear_regression/04_metrics.png)

| Metric | Formula | Read it as | Use when |
|---|---|---|---|
| **MAE** | $\frac{1}{n}\sum \lvert y_i - \hat{y}_i\rvert$ | average absolute error, in target units | robust to outliers; easy to explain |
| **MSE** | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ | the training loss | penalises big errors heavily |
| **RMSE** | $\sqrt{\text{MSE}}$ | "typical" error, in target units | big errors are costly (energy, finance) |
| **R²** | $1 - \frac{\sum (y_i-\hat{y}_i)^2}{\sum (y_i-\bar{y})^2}$ | share of variance explained; 1 is perfect, 0 is as good as predicting the mean, < 0 is worse | comparing models on the same data |
| **Adjusted R²** | $1 - (1-R^2)\frac{n-1}{n-d-1}$ | R² penalised for extra features | comparing models with different numbers of features |
| **MAPE** | $\frac{100}{n}\sum \left\lvert \frac{y_i - \hat{y}_i}{y_i}\right\rvert$ | average % error | business reporting; avoid when $y$ can be 0 |

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mae  = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2   = r2_score(y_test, y_pred)
```

**Rules of thumb:** always report metrics on a **held-out** set; compare against the **baseline** of predicting the mean (R² = 0); report RMSE *and* MAE (if RMSE ≫ MAE, a few large errors dominate).

## 9. Assumptions and residual diagnostics

Remember **LINE**, plus one more:

| Assumption | What breaks if it fails | How to check | Fix |
|---|---|---|---|
| **L**inearity | biased predictions | residual-vs-fitted shows a curve | add features ($x^2$, logs, interactions) or a non-linear model |
| **I**ndependent errors | wrong standard errors | residuals vs time (autocorrelation) | time-series models, lag features |
| **N**ormal errors | p-values and intervals off (predictions are still fine) | Q-Q plot | transform $y$ (log), robust regression |
| **E**qual variance | inefficient estimates; misleading intervals | funnel shape in residuals | log-transform $y$, weighted least squares |
| No strong multicollinearity | unstable, uninterpretable coefficients | VIF > 5–10, condition number | ridge, drop or combine features, PCA |

![Residual diagnostics](figures/linear_regression/03_residual_diagnostics.png)

## 10. When is linear regression the right choice?

**Choose it when:**
- the relationship is roughly linear (check scatter and residual plots);
- you need **interpretability**: each coefficient is an effect size you can explain to a manager, doctor or regulator;
- data is small or medium, and you want a strong, fast, low-variance **baseline**;
- you need uncertainty (confidence and prediction intervals) or inference (which features matter);
- the setting is **regulated** (credit, insurance, healthcare), where explainable models are preferred.

**Choose something else when:**
- the relationships are strongly non-linear or involve interactions → gradient boosting, random forests, neural nets;
- the target is a category → logistic regression and other classifiers;
- the target is a count or a positive skewed quantity → Poisson or Gamma GLMs (or log-transform $y$);
- there are many more features than rows ($d \gg n$) → ridge, lasso or elastic net (never plain OLS);
- the outliers are heavy → Huber or quantile regression;
- the observations are time-dependent → ARIMA, Prophet, or lag-feature models.

## 11. Applications

| Domain | Example | Typical features |
|---|---|---|
| Finance | predict a loan's expected loss; estimate a stock's beta (CAPM) | income, debt ratio, market return |
| Real estate | house price estimation | size, location, age, rooms |
| Energy and power systems | electricity load forecasting; grid sensor calibration | temperature, hour, day of week |
| Healthcare | blood pressure or dosage vs patient factors; medical cost | age, BMI, smoking, medications |
| Marketing | sales vs advertising spend (marketing-mix models) | spend per channel, season, price |
| Operations | delivery time, demand forecasting | distance, traffic, volume |
| Science and engineering | calibration curves, physical laws (Hooke's law) | measured inputs |
| ML practice | baseline for any regression task; the final layer of many neural nets is linear regression on learned features | anything |

## 12. Complexity

| | Training | Prediction | Memory |
|---|---|---|---|
| Closed form | $O(nd^2 + d^3)$ | $O(d)$ per row | $O(d^2)$ |
| Gradient descent | $O(nd)$ per iteration | $O(d)$ per row | $O(d)$ |

Use the closed form up to a few thousand features; use (mini-batch) gradient descent beyond that or for streaming data.

**Common bugs:** forgetting the bias; penalising the bias; `np.linalg.inv` instead of `solve`; not scaling before gradient descent or regularisation; shape `(n, 1)` vs `(n,)` broadcasting silently producing an `(n, n)` matrix; evaluating on the training set.

## 13. Interview Q&A

1. **Why squared error and not absolute error?** It's convex, smooth and has a closed form, and it's the maximum-likelihood fit under Gaussian noise. Absolute error (MAE, median regression) is more robust to outliers but not differentiable at 0.
2. **Closed form vs gradient descent?** The closed form is exact but $O(d^3)$ and needs $X^\top X$ to be invertible. Gradient descent scales to large $n$ and $d$ and works for any differentiable loss.
3. **What do L1 and L2 regularisation do?** L2 (ridge) shrinks all weights smoothly and handles collinearity. L1 (lasso) drives some weights to exactly 0, which is feature selection. The geometry: an L2 ball is round, while an L1 ball has corners on the axes.
4. **How do you interpret a coefficient?** The expected change in $y$ for a one-unit increase in that feature, **holding the others fixed**. It is *not* causal unless the design supports it.
5. **What is multicollinearity and why does it matter?** Highly correlated features make $X^\top X$ near-singular, so coefficients become unstable with huge variance. Detect it with VIF; fix it with ridge, PCA or by dropping features.
6. **R² went up when I added a random feature. Why?** R² never decreases when you add features. Use adjusted R² or validation error instead.
7. **Your residuals fan out. What does that mean and what do you do?** That's heteroscedasticity. Log-transform the target, use weighted least squares, or report robust standard errors.
8. **How would you train on 1 billion rows?** Mini-batch SGD streaming from disk, or distributed solvers (Spark MLlib), or the normal equations computed in blocks: $X^\top X$ and $X^\top y$ are sums over rows.

## 14. Resources and books

| Resource | What to read | Why |
|---|---|---|
| *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani): [statlearning.com](https://www.statlearning.com/) (free) | Ch. 3 Linear Regression; Ch. 6 Ridge and Lasso | the clearest intuition and assumptions, with Python labs |
| *The Elements of Statistical Learning* (Hastie, Tibshirani, Friedman): [free PDF](https://hastie.su.domains/ElemStatLearn/) | Ch. 3 | the deeper maths: geometry, shrinkage |
| *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong): [mml-book.github.io](https://mml-book.github.io/) (free) | Ch. 9 Linear Regression | MLE, MAP and the Bayesian view, step by step |
| *Pattern Recognition and Machine Learning* (Bishop): [free PDF](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/) | Ch. 3 | the probabilistic treatment |
| *Probabilistic Machine Learning: An Introduction* (Murphy): [free](https://probml.github.io/pml-book/book1.html) | Ch. 11 | modern, thorough |
| Stanford CS229 lecture notes: [main notes](https://cs229.stanford.edu/main_notes.pdf) | Part I | the LMS rule, normal equations, the probabilistic interpretation |
| *Hands-On Machine Learning* (Géron, O'Reilly) | Ch. 4 Training Models | practical gradient descent variants and regularisation |
| scikit-learn user guide: [Linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [Regression metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics) | — | every parameter and metric |
| StatQuest (YouTube): [channel](https://www.youtube.com/@statquest) | "Linear Regression", "Gradient Descent", "Regularization" | quick visual intuition before interviews |

---

### What's next

**Day 2 of the plan: [Ridge & lasso →](01b_ridge_lasso.md)** Add an L2 or L1 penalty to this same model.

**[2 · Logistic regression →](02_logistic_regression.md)** Same linear model and the same gradient-descent loop, but squashed through a sigmoid to predict probabilities for classification, with cross-entropy instead of squared error. The gradient comes out almost identical: $\frac{1}{n}X^\top(p - y)$.
