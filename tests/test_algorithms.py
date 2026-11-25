"""Each test compares your NumPy implementation with scikit-learn."""
import numpy as np
import pytest
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from conftest import implemented, load


def scaled_split(X, y, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y if len(np.unique(y)) < 20 else None)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


def binary_data():
    X, y = datasets.load_breast_cancer(return_X_y=True)
    return scaled_split(X, y)


def iris_data():
    X, y = datasets.load_iris(return_X_y=True)
    return scaled_split(X, y)


# 1. Linear regression ------------------------------------------------------
@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_linear_regression_closed_form_matches_ridge(l2):
    from sklearn.linear_model import Ridge, LinearRegression as SkLR
    X, y = datasets.load_diabetes(return_X_y=True)
    mine = implemented(load("linear_regression").LinearRegression(method="closed_form", l2=l2).fit, X, y)
    ref = SkLR().fit(X, y) if l2 == 0 else Ridge(alpha=len(X) * l2).fit(X, y)
    np.testing.assert_allclose(mine.w, ref.coef_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(mine.b, ref.intercept_, rtol=1e-6, atol=1e-6)


def test_linear_regression_gd_converges_to_closed_form():
    X, y = datasets.load_diabetes(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    LR = load("linear_regression").LinearRegression
    cf = implemented(LR(method="closed_form").fit, X, y)
    gd = implemented(LR(method="gd", lr=0.1, n_iters=20000).fit, X, y)
    np.testing.assert_allclose(gd.predict(X), cf.predict(X), rtol=1e-3, atol=1e-2)
    assert gd.loss_history[-1] <= gd.loss_history[0]


# 2. Logistic regression ----------------------------------------------------
def test_logistic_regression_accuracy():
    from sklearn.linear_model import LogisticRegression as SkLog
    Xtr, Xte, ytr, yte = binary_data()
    mine = implemented(load("logistic_regression").LogisticRegression(lr=0.1, n_iters=3000).fit, Xtr, ytr)
    ref = SkLog(max_iter=5000).fit(Xtr, ytr)
    acc_mine = (mine.predict(Xte) == yte).mean()
    acc_ref = (ref.predict(Xte) == yte).mean()
    assert acc_mine >= acc_ref - 0.03, (acc_mine, acc_ref)
    p = mine.predict_proba(Xte)
    assert p.shape == (len(Xte),) and np.all((p >= 0) & (p <= 1))


# 3. KNN --------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 5, 15])
def test_knn_matches_sklearn(k):
    from sklearn.neighbors import KNeighborsClassifier
    Xtr, Xte, ytr, yte = iris_data()
    mine = implemented(load("knn").KNNClassifier(k=k).fit, Xtr, ytr)
    ref = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(Xtr, ytr)
    agree = (mine.predict(Xte) == ref.predict(Xte)).mean()
    assert agree >= 0.95, agree  # tiny differences only from tie-breaking


# 4. Gaussian Naive Bayes ---------------------------------------------------
def test_naive_bayes_matches_sklearn():
    from sklearn.naive_bayes import GaussianNB
    Xtr, Xte, ytr, yte = iris_data()
    mine = implemented(load("naive_bayes").GaussianNaiveBayes().fit, Xtr, ytr)
    ref = GaussianNB().fit(Xtr, ytr)
    np.testing.assert_allclose(mine.predict_proba(Xte), ref.predict_proba(Xte), atol=1e-6)
    assert np.array_equal(mine.predict(Xte), ref.predict(Xte))


# 5. K-means ----------------------------------------------------------------
def test_kmeans_inertia_close_to_sklearn():
    from sklearn.cluster import KMeans as SkKMeans
    X, _ = datasets.make_blobs(n_samples=600, centers=4, cluster_std=1.2, random_state=0)
    mine = implemented(load("kmeans").KMeans(k=4, seed=0).fit, X)
    ref = SkKMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    assert mine.inertia_ <= ref.inertia_ * 1.05, (mine.inertia_, ref.inertia_)
    labels = mine.predict(X)
    assert labels.shape == (len(X),) and set(np.unique(labels)) <= set(range(4))


# 6. Decision tree ----------------------------------------------------------
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_decision_tree_accuracy(criterion):
    from sklearn.tree import DecisionTreeClassifier as SkTree
    Xtr, Xte, ytr, yte = binary_data()
    mine = implemented(load("decision_tree").DecisionTreeClassifier(max_depth=4, criterion=criterion).fit, Xtr, ytr)
    ref = SkTree(max_depth=4, criterion=criterion, random_state=0).fit(Xtr, ytr)
    acc_mine = (mine.predict(Xte) == yte).mean()
    acc_ref = (ref.predict(Xte) == yte).mean()
    assert acc_mine >= acc_ref - 0.04, (acc_mine, acc_ref)


def test_decision_tree_fits_training_data_when_deep():
    Xtr, _, ytr, _ = iris_data()
    mine = implemented(load("decision_tree").DecisionTreeClassifier(max_depth=20).fit, Xtr, ytr)
    assert (mine.predict(Xtr) == ytr).mean() >= 0.99


# 7. Random forest ----------------------------------------------------------
def test_random_forest_beats_or_matches_single_tree():
    Xtr, Xte, ytr, yte = binary_data()
    forest = implemented(load("random_forest").RandomForestClassifier(n_trees=40, max_depth=6, seed=0).fit, Xtr, ytr)
    acc = (forest.predict(Xte) == yte).mean()
    assert acc >= 0.93, acc


# 8. Gradient boosting ------------------------------------------------------
def test_gradient_boosting_mse_close_to_sklearn():
    from sklearn.ensemble import GradientBoostingRegressor as SkGBR
    X, y = datasets.make_friedman1(n_samples=600, noise=0.5, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    mine = implemented(load("gradient_boosting").GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3).fit, Xtr, ytr)
    ref = SkGBR(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0).fit(Xtr, ytr)
    mse_mine = np.mean((mine.predict(Xte) - yte) ** 2)
    mse_ref = np.mean((ref.predict(Xte) - yte) ** 2)
    assert mse_mine <= mse_ref * 1.15, (mse_mine, mse_ref)


# 9. Linear SVM -------------------------------------------------------------
def test_linear_svm_accuracy():
    from sklearn.svm import LinearSVC
    Xtr, Xte, ytr, yte = binary_data()
    mine = implemented(load("svm").LinearSVM(C=1.0, lr=0.01, n_iters=2000).fit, Xtr, ytr)
    ref = LinearSVC(C=1.0, max_iter=10000).fit(Xtr, ytr)
    acc_mine = (mine.predict(Xte) == yte).mean()
    acc_ref = (ref.predict(Xte) == yte).mean()
    assert acc_mine >= acc_ref - 0.03, (acc_mine, acc_ref)
    assert set(np.unique(mine.predict(Xte))) <= {0, 1}


# 10. PCA -------------------------------------------------------------------
def test_pca_matches_sklearn():
    from sklearn.decomposition import PCA as SkPCA
    X, _ = datasets.load_iris(return_X_y=True)
    mine = implemented(load("pca").PCA(n_components=2).fit, X)
    ref = SkPCA(n_components=2).fit(X)
    np.testing.assert_allclose(mine.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-6)
    # Components are only defined up to sign:
    np.testing.assert_allclose(np.abs(mine.components_), np.abs(ref.components_), atol=1e-6)
    assert mine.transform(X).shape == (len(X), 2)


# 11. MLP -------------------------------------------------------------------
def test_mlp_learns_iris():
    Xtr, Xte, ytr, yte = iris_data()
    mine = implemented(load("mlp").MLPClassifier(hidden=32, lr=0.1, epochs=1000, seed=0).fit, Xtr, ytr)
    acc = (mine.predict(Xte) == yte).mean()
    assert acc >= 0.9, acc
    p = mine.predict_proba(Xte)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)


# Bonus: attention -----------------------------------------------------------
def test_attention_matches_reference(rng):
    Q, K, V = rng.normal(size=(4, 8)), rng.normal(size=(6, 8)), rng.normal(size=(6, 5))
    mask = np.zeros((4, 6)); mask[:, -2:] = -np.inf
    out, w = implemented(load("attention").scaled_dot_product_attention, Q, K, V, mask)
    s = Q @ K.T / np.sqrt(8) + mask
    e = np.exp(s - s.max(axis=1, keepdims=True)); ref_w = e / e.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(w, ref_w, atol=1e-8)
    np.testing.assert_allclose(out, ref_w @ V, atol=1e-8)
    assert np.allclose(w[:, -2:], 0)
