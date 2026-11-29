# Day 5 / 30 of ML Foundations: k-nearest neighbours 📍

![k-nearest neighbours](day05_knn.png)

Day 5 is a model with no training at all. Store the data, find the k closest points, and let them vote.

🔹 **k is a bias–variance dial.** k = 1 gets 100% on the training data and draws jagged islands around single points. k = 25 gives a smooth boundary. Choose k by cross-validation.

🔹 **Scaling matters more than k here.** On the wine dataset (13 features), one feature, proline, holds 99.8% of the raw variance. So raw distance mostly compares proline.
- Raw features, best k: 72.2% test accuracy
- Standardised features, best k: 98.1% test accuracy
(k was chosen on the training data only. The test set is small: 54 wines.)

🔹 **The vectorisation trick:** ‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b
One matrix product replaces two Python loops. For 500 × 2000 points, that was about 0.7 s vs 3 ms.

🔹 **The curse of dimensionality.** With 500 random points in 1000 dimensions, the nearest point is 90% as far away as the farthest one. "Nearest" stops meaning much.

**In today's guide:**
- ✅ A NumPy classifier and regressor. The classifier gave the same predictions as scikit-learn on iris, wine and breast cancer.
- ✅ Scaling inside the pipeline, so nothing leaks between folds.
- ✅ An experiment: adding 500 noise features drops accuracy from 95% to 65%.

**Interview takeaways:**
1. Use argpartition, not argsort: O(n) vs O(n log n) per query.
2. 1-NN has 100% training accuracy (unless duplicates disagree), so it tells you nothing.
3. At scale, use approximate search (HNSW, FAISS). It is the idea behind vector search.

Full guide with the math, code and 11 interview questions: [Day 5 · k-nearest neighbours](../notes/03_knn.md)

Day 6 tomorrow: Gaussian Naive Bayes (Bayes' rule, the independence assumption, and log-space).

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
