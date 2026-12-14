# Day 17 / 30 of ML Foundations: PCA 🔦

![PCA](day17_pca.png)

Hold a pencil under a lamp. From one angle its shadow is a long line, from another it is a dot. PCA finds the angle with the longest shadow.

🔹 **Two goals, one answer.** Keep the most variance, or lose the least when rebuilding the data. By Pythagoras the two always add up to the same total, so the best direction is the same.

🔹 **The math is short.** Maximise vᵀSv with ‖v‖ = 1. You get Sv = λv: an eigenvector of the covariance matrix. Its eigenvalue is the variance it holds.

🔹 **Scale first.** On the raw wine data, PC1 explains 99.8% of the variance. It sounds great. But PC1 is just one column, proline, measured in large numbers. After scaling, PC1 explains 36.2% and mixes many columns.

🔹 **Centre too.** Without centring, the first direction on digits is the mean image. Its similarity to the true first component: 0.007.

🔹 **Why libraries use the SVD.** Forming XᵀX squares the singular values. A true value of 10⁻⁸ comes back 18% wrong. The SVD of X gets it right to 2e-10.

**In today's guide:**
- ✅ PCA derived from both goals.
- ✅ A short NumPy version that matches scikit-learn on four datasets.
- ✅ SVD vs covariance, tested on matrices with known answers.

**Interview takeaways:**
1. Centre always. Scale when the units differ.
2. A high "variance explained" can just mean one column has big numbers.
3. Opposite signs between libraries are not a bug.

Full guide with the math, code and 11 interview questions: [Day 17 · PCA](../notes/10_pca.md)

Day 18 next: how many components to keep, and when PCA throws away the answer.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
