# Day 6 / 30 of ML Foundations: Gaussian Naive Bayes 🔔

![Gaussian Naive Bayes](day06_naive_bayes.png)

Day 6 is a classifier that fits in one pass over the data. No gradient descent. Just a mean and a variance per feature, per class.

🔹 **The model:** P(class | x) ∝ P(class) × ∏ p(xⱼ | class)
The "naive" part is the product. It assumes features are independent inside a class.

🔹 **Always work in log space.** With a density of 0.1 per feature, the plain product becomes exactly 0 at 324 features in double precision. The sum of logs is fine.

🔹 **Good ranking, bad probabilities.** On the breast-cancer data, ROC-AUC is 0.978. But of 15 wrong predictions, 9 were made with more than 99% confidence.

🔹 **Why so overconfident?** Correlated features are counted as separate evidence. Repeat one feature 10 times:
- ROC-AUC: 0.942 → 0.942 (no new information)
- Log-loss: 0.28 → 1.20
- Predictions below 1% or above 99%: 15% → 92%

🔹 **"Naive Bayes wins on small data"? Not clearly, here.** It plateaus after about 15 examples, but is only level with logistic regression at 10 to 15. After that, logistic regression pulls ahead (95.3% vs 91.2% on the full training set).

**In today's guide:**
- ✅ The closed-form derivation of the priors, means and variances.
- ✅ NumPy code that matches scikit-learn's GaussianNB on iris, wine and breast cancer.
- ✅ The log-sum-exp trick, variance smoothing and calibration.

**Interview takeaways:**
1. It is generative: it models how each class produces data.
2. Gaussian NB is QDA with diagonal covariances.
3. If you need the probability itself, calibrate. Sigmoid calibration cut log-loss from 0.85 to 0.27 here.

Full guide with the math, code and 11 interview questions: [Day 6 · Gaussian Naive Bayes](../notes/04_naive_bayes.md)

Day 7 tomorrow: Project 1, a credit-default mini-project with the first four models.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
