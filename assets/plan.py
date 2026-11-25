"""The 30-day plan: single source for the roadmap figure and the README tables."""

PHASES = {
    "opt": ("Optimization basics", "#E76F51"),
    "prob": ("Distance & probability", "#E9C46A"),
    "tree": ("Trees & ensembles", "#2A9D8F"),
    "geo": ("Geometry & neural nets", "#457B9D"),
    "int": ("Interview mastery", "#7B2CBF"),
    "rev": ("Review & projects", "#8D99AE"),
}

# (day, phase, short label for the figure, what you do that day)
DAYS = [
    (1, "opt", "Linear regression", "Derive squared loss, normal equations and the gradient; implement closed form + gradient descent; MAE/RMSE/R²"),
    (2, "opt", "Ridge & lasso", "Add L2/L1, compare with scikit-learn Ridge/Lasso, read residual plots; first timed drill of linear regression"),
    (3, "opt", "Logistic regression", "Sigmoid, cross-entropy, derive the (p − y) gradient; implement with batch gradient descent"),
    (4, "opt", "Classification metrics", "Confusion matrix, precision/recall, F1, ROC-AUC, log-loss, thresholds and class imbalance"),
    (5, "prob", "k-nearest neighbours", "Vectorised pairwise distances, majority vote, choosing k, why scaling matters"),
    (6, "prob", "Naive Bayes", "Bayes' rule, the independence assumption, Gaussian likelihoods in log-space"),
    (7, "rev", "Project 1 + drills", "Credit-default mini-project with your own linear, logistic, KNN and NB; redo 2 drills against the clock"),
    (8, "prob", "K-means", "Lloyd's algorithm, inertia, convergence; k-means++ seeding"),
    (9, "prob", "Choosing k", "Elbow, silhouette, restarts; drills on KNN and Naive Bayes"),
    (10, "tree", "Decision tree I", "Gini vs entropy, information gain, best-split search over thresholds"),
    (11, "tree", "Decision tree II", "Recursive growth, stopping rules, depth vs overfitting; drill"),
    (12, "tree", "Random forest", "Bootstrap samples, random feature subsets, majority vote, out-of-bag error"),
    (13, "tree", "Gradient boosting", "Residuals as negative gradients, regression trees, learning rate vs number of trees"),
    (14, "rev", "Project 2 + drills", "Fraud/credit tabular project: tree vs forest vs boosting; redo 2 drills"),
    (15, "geo", "Linear SVM", "Margins, hinge loss, subgradient descent, the role of C"),
    (16, "geo", "Kernels & duality", "The dual problem, the kernel trick (RBF) intuition; drill SVM"),
    (17, "geo", "PCA", "Covariance, eigenvectors vs SVD, explained variance"),
    (18, "geo", "PCA in practice", "Compression, visualisation, whitening, choosing the number of components; drill"),
    (19, "geo", "Neural net: forward", "Layers, ReLU, softmax, cross-entropy, He initialisation"),
    (20, "geo", "Backpropagation", "Derive the chain rule by hand, gradient checking with finite differences"),
    (21, "rev", "Project 3 + drills", "Digits: PCA + MLP vs SVM, all from scratch; redo 2 drills"),
    (22, "geo", "Attention (bonus)", "Q·Kᵀ/√d, masking, stable softmax, multi-head shapes"),
    (23, "int", "Validation & leakage", "Cross-validation, bias–variance, data leakage, train/val/test by time"),
    (24, "int", "Preprocessing from scratch", "Standardisation, one-hot encoding, imputation, pipelines without leaks"),
    (25, "int", "Mock interview 1", "Two random algorithms from a blank file, 25 min each, then explain them out loud"),
    (26, "int", "Mock interview 2", "One algorithm + one ML design question: which model, which metric, why"),
    (27, "int", "Theory sprint", "Rapid-fire Q&A across all 12 guides; fill the gaps you find"),
    (28, "rev", "Capstone project", "End-to-end problem using only your own implementations, compared with scikit-learn"),
    (29, "int", "Mock interview 3", "Full timed run across phases; fix your slowest algorithm"),
    (30, "rev", "Ship & share", "Polish the repo, write a short blog / LinkedIn post on what you learned"),
]
