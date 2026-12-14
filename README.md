<p align="center"><img src="assets/banner.png" alt="30 Days of ML Foundations: end to end, from scratch" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy_only-013243?logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/tested_against-scikit--learn-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/30_days_of_ML_foundations-started_24_Nov_2026-7B2CBF" />
</p>

**30 Days of ML Foundations, end to end and from scratch.** A structured 30-day path that builds the machine-learning foundation interviews and research rely on: the math behind each algorithm, a NumPy-only implementation, how to evaluate it, when to use it, and how it shows up in real projects. Each algorithm comes with a full guide page (intuition, math derivation, core code, scikit-learn usage, evaluation metrics, when to use it, applications and reading list), tests that compare it against scikit-learn, and timed drills for ML coding interviews.

**Follow along:** one topic a day for 30 days, from linear regression to neural networks, attention, validation and mock interviews. Fork the repo, start at Day 1, and use the guides, tests and drills below.

## The 30-day roadmap

<p align="center"><img src="assets/roadmap_30_days.png" alt="30-day roadmap" width="100%"></p>

**A day in the challenge (about 1.5 hours):** 15 min math → 25 min code on a timer → `pytest` against scikit-learn → interview Q&A out loud.
**Every 7th day:** a mini-project using only your own implementations, plus timed re-drills of earlier algorithms.

<details open>
<summary><b>Week 1 · Linear models and probability</b> (days 1–7)</summary>

| Day | Topic | What you do |
|---|---|---|
| 1 | [Linear regression](notes/01_linear_regression.md) | Derive squared loss, normal equations and the gradient; implement closed form + gradient descent; MAE/RMSE/R² |
| 2 | [Ridge & lasso](notes/01b_ridge_lasso.md) | Add L2/L1, compare with scikit-learn Ridge/Lasso, read residual plots; first timed drill of linear regression |
| 3 | [Logistic regression](notes/02_logistic_regression.md) | Sigmoid, cross-entropy, derive the (p − y) gradient; implement with batch gradient descent |
| 4 | [Classification metrics](notes/02b_classification_metrics.md) | Confusion matrix, precision/recall, F1, ROC-AUC, log-loss, thresholds and class imbalance |
| 5 | [k-nearest neighbours](notes/03_knn.md) | Vectorised pairwise distances, majority vote, choosing k, why scaling matters |
| 6 | [Naive Bayes](notes/04_naive_bayes.md) | Bayes' rule, the independence assumption, Gaussian likelihoods in log-space |
| 7 | [Project 1 + drills](notes/project1_credit_default.md) | Credit-default mini-project with your own linear, logistic, KNN and NB; redo 2 drills against the clock |

</details>

<details>
<summary><b>Week 2 · Clustering and trees</b> (days 8–14)</summary>

| Day | Topic | What you do |
|---|---|---|
| 8 | [K-means](notes/05_kmeans.md) | Lloyd's algorithm, inertia, convergence; k-means++ seeding |
| 9 | [Choosing k](notes/05b_choosing_k.md) | Elbow, silhouette, restarts; drills on KNN and Naive Bayes |
| 10 | [Decision tree I](notes/06_decision_tree.md) | Gini vs entropy, information gain, best-split search over thresholds |
| 11 | [Decision tree II](notes/06b_tree_growth.md) | Recursive growth, stopping rules, depth vs overfitting; drill |
| 12 | [Random forest](notes/07_random_forest.md) | Bootstrap samples, random feature subsets, majority vote, out-of-bag error |
| 13 | [Gradient boosting](notes/08_gradient_boosting.md) | Residuals as negative gradients, regression trees, learning rate vs number of trees |
| 14 | [Project 2 + drills](notes/project2_tree_ensembles.md) | Fraud/credit tabular project: tree vs forest vs boosting; redo 2 drills |

</details>

<details>
<summary><b>Week 3 · Geometry and neural networks</b> (days 15–21)</summary>

| Day | Topic | What you do |
|---|---|---|
| 15 | [Linear SVM](notes/09_svm.md) | Margins, hinge loss, subgradient descent, the role of C |
| 16 | [Kernels & duality](notes/09b_kernels.md) | The dual problem, the kernel trick (RBF) intuition; drill SVM |
| 17 | [PCA](notes/10_pca.md) | Covariance, eigenvectors vs SVD, explained variance |
| 18 | [PCA in practice](notes/10b_pca_in_practice.md) | Compression, visualisation, whitening, choosing the number of components; drill |
| 19 | [Neural net: forward](notes/11_mlp.md) | Layers, ReLU, softmax, cross-entropy, He initialisation |
| 20 | [Backpropagation](notes/11b_backprop.md) | Derive the chain rule by hand, gradient checking with finite differences |
| 21 | [Project 3 + drills](notes/project3_digits.md) | Digits: PCA + MLP vs SVM, all from scratch; redo 2 drills |

</details>

<details>
<summary><b>Week 4 · Attention and interview mastery</b> (days 22–28)</summary>

| Day | Topic | What you do |
|---|---|---|
| 22 | [Attention (bonus)](notes/12_attention.md) | Q·Kᵀ/√d, masking, stable softmax, multi-head shapes |
| 23 | Validation & leakage | Cross-validation, bias–variance, data leakage, train/val/test by time |
| 24 | Preprocessing from scratch | Standardisation, one-hot encoding, imputation, pipelines without leaks |
| 25 | Mock interview 1 | Two random algorithms from a blank file, 25 min each, then explain them out loud |
| 26 | Mock interview 2 | One algorithm + one ML design question: which model, which metric, why |
| 27 | Theory sprint | Rapid-fire Q&A across all 12 guides; fill the gaps you find |
| 28 | Capstone project | End-to-end problem using only your own implementations, compared with scikit-learn |

</details>

<details>
<summary><b>Final days</b> (days 29–30)</summary>

| Day | Topic | What you do |
|---|---|---|
| 29 | Mock interview 3 | Full timed run across phases; fix your slowest algorithm |
| 30 | Ship & share | Polish the repo, write a short blog / LinkedIn post on what you learned |

</details>

## Why build them from scratch?

Calling `model.fit()` hides the ideas that interviews and research actually test: what the loss is, how its gradient is derived, why an algorithm converges, and what breaks when its assumptions fail. Writing each algorithm in a few dozen lines of NumPy, and checking it against scikit-learn, makes those ideas concrete.

## Algorithms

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
5. **Drill:** a few days later, `python drill.py start <algorithm>` gives a blank file. Rewrite it from memory, then run `python drill.py check <algorithm>`. `python drill.py progress` shows your own attempts and best times; they stay on your machine.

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
notes/figures/    figures for the guides, and the scripts that generate them
assets/           front-page banner, 30-day roadmap (plan.py is the single source of the plan)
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
