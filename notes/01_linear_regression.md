# 1 · Linear regression

> Worked example. Every other note follows the same eight sections.

## 1. Intuition
Fit the straight line (hyperplane) that makes the squared vertical errors as small as possible. It's the baseline every regression model is compared against.

## 2. Model
$$\hat{y} = Xw + b, \qquad X \in \mathbb{R}^{n \times d},\; w \in \mathbb{R}^{d},\; b \in \mathbb{R}$$

## 3. Objective
Mean squared error with optional L2 (ridge) penalty:
$$L(w,b) = \frac{1}{2n}\lVert Xw + b - y\rVert^2 + \frac{\lambda}{2}\lVert w\rVert^2$$
The $\tfrac{1}{2}$ only makes the derivative cleaner.

## 4. Derivation
Let $r = Xw + b - y$ (the residuals).

**Gradient**
$$\frac{\partial L}{\partial w} = \frac{1}{n}X^\top r + \lambda w, \qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i r_i$$

**Closed form.** Absorb the bias: $\tilde{X} = [\mathbf{1}, X]$, $\theta = [b, w]$. Setting the gradient to zero:
$$\left(\tilde{X}^\top \tilde{X} + n\lambda R\right)\theta = \tilde{X}^\top y$$
Here $R = I$ except $R_{00}=0$ (don't penalise the bias). Solve with `np.linalg.solve`; never form the inverse.

**Link to scikit-learn's `Ridge`.** Multiply $L$ by $2n$: $\lVert r\rVert^2 + n\lambda\lVert w\rVert^2$, so `alpha = n * l2`. The test uses exactly this.

**Probabilistic view.** With Gaussian noise $y = Xw + \varepsilon$, $\varepsilon \sim \mathcal{N}(0,\sigma^2)$, maximising the likelihood is the same as minimising squared error. Adding a Gaussian prior on $w$ gives ridge.

## 5. Algorithm
```
closed form:   theta = solve(X1ᵀX1 + nλR, X1ᵀy)
gradient descent:
    w, b = 0
    repeat n_iters:
        r = Xw + b - y
        w -= lr * (Xᵀr/n + λw)
        b -= lr * mean(r)
```

## 6. Complexity
- Closed form: $O(nd^2 + d^3)$. Fine for $d$ up to a few thousand.
- Gradient descent: $O(nd)$ per iteration. Use it, or SGD, for large $n$ or $d$.

## 7. Assumptions and failure modes
- Linearity, independent errors, constant variance, no strong multicollinearity.
- Collinear features make $X^\top X$ near-singular, so coefficients explode. Ridge fixes this.
- Outliers dominate squared loss. Use Huber or MAE instead.
- Gradient descent needs **scaled features**, or it zig-zags and the learning rate must be tiny.

## 8. Interview Q&A
1. **Why squared error?** It's convex and differentiable, has a closed form, and is the maximum-likelihood fit under Gaussian noise.
2. **Closed form vs gradient descent?** The closed form is exact but costs $O(d^3)$ and needs $X^\top X$ to be invertible. Gradient descent scales and also works for regularised and non-closed-form losses.
3. **What does L2 do geometrically?** It shrinks weights toward zero and trades variance for bias. L1 (lasso) instead pushes some weights to exactly zero.
4. **How do you check the fit?** Look at R², residual plots for patterns or heteroscedasticity, and a validation set.
5. **Multicollinearity: why does it matter, and how do you detect it?** It inflates coefficient variance and makes coefficients hard to interpret. Detect it with VIF or condition numbers; fix it with ridge, PCA or by dropping features.

**Common bugs:** forgetting the bias, penalising the bias, using `inv` instead of `solve`, not scaling before gradient descent, shape `(n,1)` vs `(n,)` broadcasting.
