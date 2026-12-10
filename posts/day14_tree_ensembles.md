# Day 14 / 30 of ML Foundations: Project 2, one tree vs forest vs boosting 🌳🌲🌲

![Project 2: tree ensembles](day14_tree_ensembles.png)

Day 14 puts Week 2's tree models on the Day 7 credit data. Same 150,000 borrowers, same split, same test rows. One tree, a random forest and gradient boosting, all built from one NumPy tree builder.

🔹 **One builder, three models.** Each row carries a gradient g and a hessian h. A leaf predicts sum(g) / sum(h).
- one tree: g = y, h = 1 → the share of defaults in the leaf
- forest: the same, with bootstrap counts as weights
- boosting: g = y − p, h = p(1 − p) → one Newton step
Bin each column into ≤255 values, and a split search is one histogram. It matches scikit-learn's HistGradientBoosting to 4e-9.

🔹 **One tree overfits fast.** Validation ROC-AUC peaks at depth 5–6 (0.846). At depth 20 it is 0.557, close to a coin flip. On test, one tree loses to logistic regression: 0.843 vs 0.856.

🔹 **Ensembles win, by about 0.01.**
- logistic regression (Day 7): 0.856
- random forest: 0.865
- gradient boosting: 0.866
Bootstrap intervals put both ensembles above logistic regression. Forest vs boosting is a tie.

🔹 **Trees skip the cleaning.** On the raw columns, logistic regression scores 0.707. Boosting still scores 0.865. A split only asks "is x ≤ t?", so logs, scaling and long tails change nothing.

🔹 **Tuning lessons.** In the forest, 2 random columns per split beat 5. Leaves of 10+ rows beat leaves of 1. In boosting, depth 2–5 tie once the number of trees is chosen by early stopping. A learning rate of 1.0 broke after one tree.

**In today's guide:**
- ✅ Why a Gini split equals a squared-error split for 0/1 labels.
- ✅ Histogram splits and out-of-bag scores in NumPy.
- ✅ Why scikit-learn differs on a few rows: empty gaps and float32 gradients.

**Interview takeaways:**
1. A single tree's scores come in steps. Ensembles smooth them.
2. Pick boosting rounds with early stopping on the loss you care about.
3. Trees need less preprocessing, not none: missing values and leakage still matter.

Full guide with the code, results and 11 interview questions: [Project 2 · Tree ensembles](../notes/project2_tree_ensembles.md)

Day 15 next: linear SVMs and margins.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
