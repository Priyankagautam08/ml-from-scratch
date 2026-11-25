# ML from scratch

Core machine-learning algorithms implemented in **NumPy only**, each with its math derivation, tests against scikit-learn, and timed re-implementation drills for ML coding interviews.

![python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![numpy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![tests](https://img.shields.io/badge/tested%20against-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

## Progress

| # | Algorithm | Phase | Math note | Code | Tests | Drill 1 | Drill 2 |
|---|---|---|---|---|---|---|---|
| 1 | [Linear regression](notes/01_linear_regression.md) (closed form + GD) | Optimization | ✅ | ✅ | ✅ | ☐ | ☐ |
| 2 | [Logistic regression](notes/02_logistic_regression.md) | Optimization | ☐ | ☐ | ☐ | ☐ | ☐ |
| 3 | [k-nearest neighbours](notes/03_knn.md) | Distance & probability | ☐ | ☐ | ☐ | ☐ | ☐ |
| 4 | [Gaussian Naive Bayes](notes/04_naive_bayes.md) | Distance & probability | ☐ | ☐ | ☐ | ☐ | ☐ |
| 5 | [K-means (+ k-means++)](notes/05_kmeans.md) | Distance & probability | ☐ | ☐ | ☐ | ☐ | ☐ |
| 6 | [Decision tree (CART)](notes/06_decision_tree.md) | Trees | ☐ | ☐ | ☐ | ☐ | ☐ |
| 7 | [Random forest](notes/07_random_forest.md) | Trees | ☐ | ☐ | ☐ | ☐ | ☐ |
| 8 | [Gradient boosting](notes/08_gradient_boosting.md) | Trees | ☐ | ☐ | ☐ | ☐ | ☐ |
| 9 | [Linear SVM](notes/09_svm.md) | Geometry & nets | ☐ | ☐ | ☐ | ☐ | ☐ |
| 10 | [PCA](notes/10_pca.md) | Geometry & nets | ☐ | ☐ | ☐ | ☐ | ☐ |
| 11 | [Two-layer MLP (backprop)](notes/11_mlp.md) | Geometry & nets | ☐ | ☐ | ☐ | ☐ | ☐ |
| ★ | [Scaled dot-product attention](notes/12_attention.md) | Bonus | ☐ | ☐ | ☐ | ☐ | ☐ |

Do them **in this order**. Each phase reuses ideas from the one before, and random forest reuses your decision tree.

## The routine (about 1.5 hours per algorithm)

1. **Math (15 min):** fill in `notes/NN_<algo>.md`: model, objective, derivation, complexity.
2. **Implement (25-min timer):** write `mlscratch/<algo>.py` using only NumPy.
3. **Test:** `pytest -k <algo>` compares your output with scikit-learn.
4. **Interview Q&A:** five questions and answers at the bottom of the note.
5. **Drill (3 days later, then 1 week later):** `python drill.py start <algo>` gives you a blank copy; rewrite it from memory, then `python drill.py check <algo>`, which reports pass/fail and your time.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scikit-learn pytest
pytest -q                     # unimplemented algorithms show as "skipped"
```

## Layout

```
mlscratch/    one file per algorithm (NumPy only); linear_regression.py is a worked reference
tests/        each test compares your implementation with scikit-learn
notes/        math derivation and interview Q&A per algorithm
drill.py      timed re-implementation from a blank file (practice/ is git-ignored)
```

## What the tests check

| Algorithm | Passes when |
|---|---|
| Linear regression | coefficients equal `LinearRegression` / `Ridge` (to 1e-6); GD converges to the closed form |
| Logistic regression | test accuracy within 3 points of scikit-learn (breast cancer) |
| KNN | ≥95% of predictions match `KNeighborsClassifier` for k = 1, 5, 15 |
| Naive Bayes | probabilities equal `GaussianNB` (to 1e-6) |
| K-means | inertia within 5% of scikit-learn |
| Decision tree | accuracy within 4 points of scikit-learn (Gini and entropy); fits training data when deep |
| Random forest | test accuracy ≥ 93% |
| Gradient boosting | test MSE within 15% of scikit-learn |
| Linear SVM | accuracy within 3 points of `LinearSVC` |
| PCA | explained variance and components (up to sign) equal scikit-learn's |
| MLP | ≥ 90% accuracy on Iris; probabilities sum to 1 |
| Attention | equals a reference softmax(QKᵀ/√d + mask)V |
