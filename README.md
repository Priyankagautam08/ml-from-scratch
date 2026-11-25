# ML from scratch

The core machine-learning algorithms implemented in **NumPy only**. Each comes with a full guide page (intuition, math derivation, core code, scikit-learn usage, evaluation metrics, when to use it, applications and reading list), tests that compare it against scikit-learn, and timed drills for ML coding interviews.

![python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![numpy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![tests](https://img.shields.io/badge/tested%20against-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

## Why build them from scratch?

Calling `model.fit()` hides the ideas that interviews and research actually test: what the loss is, how its gradient is derived, why an algorithm converges, and what breaks when its assumptions fail. Writing each algorithm in a few dozen lines of NumPy, and checking it against scikit-learn, makes those ideas concrete.

## Roadmap

The algorithms are ordered so that each one reuses ideas from the previous ones.

| # | Algorithm | Guide | Code | Key ideas |
|---|---|---|---|---|
| | **Phase 1 · Optimization basics** | | | |
| 1 | Linear regression | [guide](notes/01_linear_regression.md) | [code](mlscratch/linear_regression.py) | squared loss, normal equations, gradient descent, L2 |
| 2 | Logistic regression | [guide](notes/02_logistic_regression.md) | [code](mlscratch/logistic_regression.py) | sigmoid, cross-entropy, gradient $(p - y)$ |
| | **Phase 2 · Distance and probability** | | | |
| 3 | k-nearest neighbours | [guide](notes/03_knn.md) | [code](mlscratch/knn.py) | distances, vectorised pairwise distances, voting |
| 4 | Gaussian Naive Bayes | [guide](notes/04_naive_bayes.md) | [code](mlscratch/naive_bayes.py) | Bayes' rule, independence, log-space |
| 5 | K-means (+ k-means++) | [guide](notes/05_kmeans.md) | [code](mlscratch/kmeans.py) | Lloyd's algorithm, inertia, $D^2$ seeding |
| | **Phase 3 · Trees and ensembles** | | | |
| 6 | Decision tree (CART) | [guide](notes/06_decision_tree.md) | [code](mlscratch/decision_tree.py) | Gini, entropy, greedy splits |
| 7 | Random forest | [guide](notes/07_random_forest.md) | [code](mlscratch/random_forest.py) | bootstrap, feature bagging, variance reduction |
| 8 | Gradient boosting | [guide](notes/08_gradient_boosting.md) | [code](mlscratch/gradient_boosting.py) | residuals as negative gradients, shrinkage |
| | **Phase 4 · Geometry and neural networks** | | | |
| 9 | Linear SVM | [guide](notes/09_svm.md) | [code](mlscratch/svm.py) | margin, hinge loss, subgradients |
| 10 | PCA | [guide](notes/10_pca.md) | [code](mlscratch/pca.py) | covariance, SVD, explained variance |
| 11 | Two-layer neural network | [guide](notes/11_mlp.md) | [code](mlscratch/mlp.py) | forward pass, backpropagation, softmax |
| ★ | Scaled dot-product attention | [guide](notes/12_attention.md) | [code](mlscratch/attention.py) | $QK^\top/\sqrt{d}$, softmax, masking |

## What each guide covers

Every guide follows the structure of the [linear regression guide](notes/01_linear_regression.md):

1. **Intuition**, with a figure
2. **Model** and **objective**
3. **Derivation**: gradient or update rule, step by step
4. **Core Python code**: the bare-bones loop you would write in an interview
5. **Using scikit-learn**: key parameters and which variant to pick
6. **Evaluation metrics**: formulas, how to read them, when to use each
7. **Assumptions and diagnostics**
8. **When it's the right choice**, and when it isn't
9. **Applications** across domains
10. **Complexity** and common bugs
11. **Interview Q&A**
12. **Resources and books**, and what to learn next

## How to study each algorithm

1. **Math (15 min):** read or derive the objective and gradient on paper.
2. **Implement (25-minute timer):** write `mlscratch/<algorithm>.py` with NumPy only.
3. **Test:** `pytest -k <algorithm>` checks your output against scikit-learn.
4. **Explain:** answer the interview questions out loud.
5. **Drill:** a few days later, `python drill.py start <algorithm>` gives a blank file. Rewrite it from memory, then run `python drill.py check <algorithm>`.

## Setup

```bash
git clone https://github.com/Priyankagautam08/ml-from-scratch.git && cd ml-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                     # algorithms not written yet show as "skipped"
```

## Repository layout

```
mlscratch/        one file per algorithm (NumPy only)
tests/            each test compares the implementation with scikit-learn
notes/            one guide page per algorithm
notes/figures/    figures and the scripts that generate them
drill.py          timed re-implementation from a blank file
```

## What the tests check

| Algorithm | Passes when |
|---|---|
| Linear regression | coefficients equal scikit-learn's `LinearRegression` / `Ridge` (to 1e-6); gradient descent converges to the closed form |
| Logistic regression | test accuracy within 3 points of scikit-learn (breast-cancer data) |
| KNN | ≥95% of predictions match `KNeighborsClassifier` for k = 1, 5, 15 |
| Naive Bayes | probabilities equal `GaussianNB` (to 1e-6) |
| K-means | inertia within 5% of scikit-learn |
| Decision tree | accuracy within 4 points of scikit-learn (Gini and entropy); fits the training data when deep |
| Random forest | test accuracy ≥ 93% |
| Gradient boosting | test MSE within 15% of scikit-learn |
| Linear SVM | accuracy within 3 points of `LinearSVC` |
| PCA | explained variance and components (up to sign) equal scikit-learn's |
| Two-layer network | ≥ 90% accuracy on Iris; probabilities sum to 1 |
| Attention | equals a reference softmax(QKᵀ/√d + mask)·V |

## General references

- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani): [statlearning.com](https://www.statlearning.com/), free
- *The Elements of Statistical Learning* (Hastie, Tibshirani, Friedman): [free PDF](https://hastie.su.domains/ElemStatLearn/)
- *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong): [mml-book.github.io](https://mml-book.github.io/), free
- *Pattern Recognition and Machine Learning* (Bishop): [free PDF](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/)
- Stanford CS229 lecture notes: [cs229.stanford.edu](https://cs229.stanford.edu/main_notes.pdf)
- scikit-learn user guide: [scikit-learn.org](https://scikit-learn.org/stable/user_guide.html)
