# 9b · Kernels and duality (Day 16)

[← Day 15 · Linear SVM](09_svm.md) · [Overview](../README.md) · **Next: [PCA →](10_pca.md)**

Day 15's SVM draws straight lines. Many problems need curves. The fix has two steps. First, rewrite the problem so the data appears only inside dot products: the **dual**. Second, replace the dot product with a **kernel**. The training algorithm stays the same, and the boundary bends.

**On this page:** [Intuition](#1-intuition) · [Model](#2-model) · [Objective](#3-objective) · [Derivation](#4-derivation-from-primal-to-dual) · [Algorithm](#5-training--algorithm-smo) · [Core Python code](#6-core-python-code) · [scikit-learn](#7-using-scikit-learn) · [Evaluation](#8-evaluation-results) · [Assumptions](#9-assumptions-and-diagnostics) · [When to use it](#10-when-is-it-the-right-choice) · [Applications](#11-applications) · [Complexity](#12-complexity) · [Drill](#drill-the-svm-again) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Kernels overview](figures/kernels/01_overview.png)

> Drill: `python drill.py start svm` · Figure script: [`posts/make_day16_image.py`](../posts/make_day16_image.py)

---

## 1. Intuition

Panel 1 shows a ring around a blob. No straight line separates them. Add one feature, $x_1^2 + x_2^2$, and the blob sits low while the ring sits high. A flat cut now works. Back in the original space, that flat cut is a circle.

Adding features by hand does not scale. All pairwise products of 1,000 columns is about 500,000 features. The kernel trick gets the same model without ever building them.

## 2. Model

$$f(x) = \sum_{i \in SV} \alpha_i\, y_i\, k(x_i, x) + b$$

A new point is compared with each support vector. Each one votes for its own class, with weight $\alpha_i$, and similar ones vote louder.

| Kernel | $k(x, z)$ | Hidden features |
|---|---|---|
| linear | $x^\top z$ | the columns themselves |
| polynomial | $(x^\top z + c)^d$ | all products up to degree $d$ |
| RBF (Gaussian) | $\exp(-\gamma \lVert x - z \rVert^2)$ | infinitely many |

**A kernel you can check by hand.** In two dimensions, $(x^\top z)^2 = \phi(x)^\top \phi(z)$ with $\phi(x) = (x_1^2,\ \sqrt2\, x_1 x_2,\ x_2^2)$. Left side: one dot product and a square. Right side: build three features first. Same number.

## 3. Objective

The dual problem has one variable $\alpha_i$ per training point:

$$\max_{\alpha}\ \sum_i \alpha_i - \tfrac12 \sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, k(x_i, x_j) \quad \text{subject to} \quad 0 \le \alpha_i \le C,\ \ \sum_i \alpha_i y_i = 0$$

Here $C$ multiplies the **sum** of hinge losses, as in scikit-learn. (Day 15 used the mean.)

## 4. Derivation: from primal to dual

**Primal with slack.** Write the hinge loss as a slack $\xi_i \ge 0$:

$$\min_{w, b, \xi}\ \tfrac12 \lVert w \rVert^2 + C \sum_i \xi_i \quad \text{subject to} \quad y_i(w^\top x_i + b) \ge 1 - \xi_i$$

**Lagrangian.** Give each margin constraint a multiplier $\alpha_i \ge 0$ and each $\xi_i \ge 0$ a multiplier $\mu_i \ge 0$. Set the derivatives to zero:

- by $w$: $\ w = \sum_i \alpha_i y_i x_i$
- by $b$: $\ \sum_i \alpha_i y_i = 0$
- by $\xi_i$: $\ C = \alpha_i + \mu_i$, so $\alpha_i \le C$

Substitute $w$ back and everything except the dual in section 3 cancels. The data appears only as $x_i^\top x_j$. Replace it with $k(x_i, x_j)$ and the derivation is done.

**What $\alpha$ tells you (KKT conditions):**

| $\alpha_i$ | Where the point is | Panel 2 |
|---|---|---|
| 0 | outside the street, correct | 213 of 300 |
| between 0 and $C$ | exactly on the edge | 12 |
| $C$ | inside the street or misclassified | 75 |

**Which functions are valid kernels?** Those whose matrix $K_{ij} = k(x_i, x_j)$ is symmetric and positive semi-definite for any set of points (Mercer's condition). Then a hidden feature map exists.

## 5. Training / algorithm: SMO

The constraint $\sum_i \alpha_i y_i = 0$ means one $\alpha$ cannot move alone. Sequential minimal optimisation (SMO) moves two at a time, and each two-variable step has an exact answer.

```
alpha = 0, grad = -1
repeat:
    i = point that gains most from raising y*alpha    (if its box allows)
    j = point that gains most from lowering y*alpha   (if its box allows)
    if the two gains differ by less than tol: stop
    step = difference / (K_ii + K_jj - 2 K_ij)
    clip the step so both alphas stay in [0, C]
    update alpha_i, alpha_j and the gradient
```

scikit-learn's `SVC` (LIBSVM) follows the same scheme, with a better rule for choosing $j$ and a cache for kernel rows.

## 6. Core Python code

```python
import numpy as np

def rbf(A, B, gamma):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))

class KernelSVM:
    def __init__(self, C=1.0, gamma=1.0, tol=1e-3, max_iter=100_000):
        self.C, self.gamma, self.tol, self.max_iter = C, gamma, tol, max_iter

    def fit(self, X, y):
        s = np.where(y == 1, 1.0, -1.0)
        K = rbf(X, X, self.gamma)
        a = np.zeros(len(s))
        grad = -np.ones(len(s))                          # gradient of 1/2 a'Qa - sum(a)
        for self.n_iter_ in range(self.max_iter):
            v = -s * grad
            up = np.where(s > 0, a < self.C, a > 0)      # s*a can still go up
            low = np.where(s > 0, a > 0, a < self.C)     # s*a can still go down
            i = np.argmax(np.where(up, v, -np.inf))
            j = np.argmin(np.where(low, v, np.inf))
            if v[i] - v[j] < self.tol:                   # optimal: no pair left to improve
                break
            step = (v[i] - v[j]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            room_i = self.C - a[i] if s[i] > 0 else a[i]
            room_j = a[j] if s[j] > 0 else self.C - a[j]
            step = min(step, room_i, room_j)             # stay inside the box [0, C]
            a[i] = self.C if (step == room_i and s[i] > 0) else 0.0 if step == room_i else a[i] + s[i] * step
            a[j] = 0.0 if (step == room_j and s[j] > 0) else self.C if step == room_j else a[j] - s[j] * step
            grad += s * step * (K[:, i] - K[:, j])
        self.b = (v[i] + v[j]) / 2
        sv = a > 0
        self.support_, self.alpha_ = np.flatnonzero(sv), a[sv]
        self.X_sv, self.coef_ = X[sv], a[sv] * s[sv]     # only support vectors are kept
        return self

    def decision_function(self, X):
        return rbf(X, self.X_sv, self.gamma) @ self.coef_ + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
```

## 7. Using scikit-learn

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1, 10]}
search = GridSearchCV(pipe, grid, cv=5).fit(X_train, y_train)
```

| Parameter | Meaning | Start with |
|---|---|---|
| `C` | price of a violation | 1, then powers of 10 |
| `gamma` | how fast similarity fades with distance | `"scale"`, which is $1 / (p \cdot \text{Var}(X))$ |
| `kernel` | shape of the boundary | `"rbf"`; use `LinearSVC` for wide, sparse data |

**Checked against scikit-learn.** Scores from our solver vs `SVC`, stopping tolerance 1e-8:

| Data | $C$ | Support vectors (ours / SVC) | Largest score difference |
|---|---|---|---|
| breast cancer, $\gamma = 1/30$ | 1 | 104 / 104 | 2e-7 |
| two moons, $\gamma = 1$ | 1 | 148 / 148 | 5e-7 |
| two moons, $\gamma = 1$ | 100 | 126 / 126 | 2e-4 |
| circles, $\gamma = 1$ | 1 | 45 / 45 | 2e-7 |

Large $C$ needs many more steps. The two-moons run with $C = 100$ hit the 100,000-step limit, which is why its difference is larger. As a second check, the primal and dual values agree on breast cancer: both are 45.76598.

## 8. Evaluation: results

Two moons with noise 0.3, 300 training and 2,000 test points. A linear SVM scores 84.8% on the test points.

**Only support vectors matter (panel 2).** Refitting on the 87 support vectors alone gives the same scores to 1e-9.

**The role of $\gamma$ (panel 3, $C = 1$):**

| $\gamma$ | Train | Test | Share of support vectors |
|---|---|---|---|
| 0.001 | 78.0% | 80.5% | 100% |
| 0.1 | 83.7% | 85.9% | 44% |
| **1** | 93.7% | **90.4%** | 29% |
| 10 | 94.0% | 90.0% | 43% |
| 100 | 98.7% | 84.4% | 88% |
| 1000 | 100% | 67.7% | 100% |

Small $\gamma$: every point looks similar to every other, and the boundary is almost straight. Large $\gamma$: each point only knows itself, and the model memorises. Both extremes make nearly every point a support vector. That share is a useful warning sign.

**Tune $C$ and $\gamma$ together (panel 4).** Good settings form a band: a larger $\gamma$ goes with a smaller $C$. Five-fold CV picks $C = 0.1$, $\gamma = 10$ with 94.0%. Its test accuracy is 89.9%, no better than $C = 1$, $\gamma = 1$ at 90.4%. The best of 30 CV scores is an optimistic number. Report the test score, not the winning CV score.

**Scaling matters even more here.** On raw breast-cancer columns with $\gamma = 1/30$, every training point becomes a support vector and test accuracy is 62.9%, the share of the larger class. Standardised: 95.8%.

## 9. Assumptions and diagnostics

- **Distance must mean something.** Standardise, and drop columns that only add noise.
- **Share of support vectors near 100%:** check scaling and $\gamma$ first.
- **$C$ at the edge of your grid:** extend the grid.
- **Slow training:** very large $C$ or unscaled data are the usual causes.

## 10. When is it the right choice?

| Good fit | Poor fit |
|---|---|
| up to some tens of thousands of rows, curved boundary | hundreds of thousands of rows or more |
| dense, numeric, scaled features | mixed columns and missing values: use trees |
| a natural similarity between objects (strings, graphs, molecules) | you need probabilities or simple explanations |

## 11. Applications

- **Handwritten digits:** RBF SVMs were among the best models on MNIST before deep networks. Day 21 uses one.
- **Bioinformatics:** string kernels compare protein sequences directly.
- **Graph kernels:** compare molecules by shared substructures.
- **Beyond SVMs:** Gaussian processes, kernel ridge regression and kernel PCA use the same trick.

## 12. Complexity

| Step | Cost |
|---|---|
| kernel matrix | $O(n^2 p)$ time, $O(n^2)$ memory |
| one SMO step | $O(n)$ |
| training | between $O(n^2)$ and $O(n^3)$ in practice |
| prediction | $O(p \cdot \text{number of support vectors})$ per row |

At 100,000 rows, the kernel matrix alone needs 80 GB. For larger data, approximate the kernel with random Fourier features or Nyström (`RBFSampler`, `Nystroem`) and train a linear model.

## Drill: the SVM again

Today's drill is the Day 15 algorithm from a blank file, on a 25-minute timer:

```bash
python drill.py start svm
```

Say these out loud before typing: labels to $\{-1, +1\}$; margin $= y(Xw + b)$; which points are active; the two gradients; the shrinking step.

## 13. Interview Q&A

**Q1. What is the kernel trick?**
The dual SVM uses the data only through dot products. Replace them with $k(x, z)$, which equals a dot product in a larger feature space. You get that larger model without computing the features.

**Q2. Why go to the dual at all?**
Two reasons. It exposes the dot products, so kernels fit in. And its size depends on the number of rows, not features, which helps when features are many or infinite.

**Q3. Why does RBF have infinitely many features?**
Expand $e^{2\gamma x^\top z}$ as a power series. It holds every power of $x^\top z$, so it holds polynomial features of every degree.

**Q4. What does $\gamma$ control?**
How fast similarity fades with distance. Large $\gamma$: short reach, wiggly boundary, overfitting. Small $\gamma$: long reach, nearly straight boundary.

**Q5. What do the values of $\alpha$ mean?**
0: the point is safe and unused. Between 0 and $C$: on the edge of the street. $C$: inside it or misclassified.

**Q6. How do you get $b$?**
From points with $0 < \alpha < C$. They satisfy $y f(x) = 1$ exactly, so solve for $b$.

**Q7. What makes a function a valid kernel?**
Its kernel matrix is symmetric and positive semi-definite for every set of points. Sums and products of valid kernels are valid too.

**Q8. Why does SMO update two variables at once?**
The constraint $\sum \alpha_i y_i = 0$. If one $\alpha$ moves, another must balance it.

**Q9. Why not use a kernel SVM on ten million rows?**
The kernel matrix grows with $n^2$. Use a linear SVM, kernel approximation, boosted trees or a network.

**Q10. Can logistic regression use kernels?**
Yes. Its solution is also a weighted sum of training points. But its loss never reaches 0, so almost all weights are nonzero and prediction is slow.

**Q11. Every training point is a support vector. What went wrong?**
Usually unscaled features or an extreme $\gamma$. Either all points look alike or none do.

## 14. Resources and books

| Resource | Section | Why |
|---|---|---|
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 9.3 | kernels with pictures |
| Stanford CS229 [lecture notes](https://cs229.stanford.edu/main_notes.pdf) | Kernel methods; SVMs | the full dual derivation and SMO |
| Platt (1998), *Sequential Minimal Optimization* | the algorithm | the original two-variable solver |
| Chang & Lin (2011), *LIBSVM: A library for support vector machines*, ACM TIST | solver section | what `SVC` runs |
| Schölkopf & Smola (2002), *Learning with Kernels* | Ch. 1–2 | the theory, in book length |

---

### What's next

**[PCA →](10_pca.md)** (Day 17) From separating points to summarising them: the directions that hold the most variance.
