# Day 3 / 30 of ML Foundations: Logistic regression 🎯

![Logistic regression](day03_logistic_regression.png)

Day 3 is the first classifier in the plan. It is Day 1's linear model with one change: pass the score through a sigmoid, so the output is a probability.

🔹 **The model:** p = σ(w·x + b), where σ(z) = 1 / (1 + e⁻ᶻ)
The score can be any number. The sigmoid turns it into a value between 0 and 1. The decision boundary (p = 0.5) is still a straight line.

🔹 **The loss: cross-entropy, not MSE.** If the true label is 1 and the model says p = 0.01, log-loss gives a penalty of 4.6. Squared error gives only about 1. Cross-entropy is also convex with a sigmoid, so gradient descent finds the global minimum.

🔹 **The gradient, from the chain rule:** ∂L/∂z = p − y
So ∇w = (1/n) Xᵀ(p − y). It has the same shape as linear regression's gradient. Neural-network output layers give the same (p − y).

**Results on the breast-cancer dataset (569 tumours, 30 features):**
- Training starts at log-loss ln 2 = 0.693, because every prediction is 0.5.
- The NumPy version matches scikit-learn's coefficients to about 1e-6.
- Held-out test set: 96.5% accuracy, ROC-AUC 0.995.

**In today's guide:**
- ✅ The (p − y) gradient, derived with the chain rule.
- ✅ Batch gradient descent with a numerically stable sigmoid.
- ✅ A match with scikit-learn, including its C = 1/(nλ) regularisation.

**Interview takeaways:**
1. A coefficient is a log-odds change. e^w is an odds ratio, which is why banks and doctors like this model.
2. On perfectly separable data, unregularised weights blow up. L2 fixes it.
3. In scikit-learn, C is the *inverse* of the regularisation strength.

Full guide with the math, code and 10 interview questions: [Day 3 · Logistic regression](../notes/02_logistic_regression.md)

Day 4 tomorrow: classification metrics (precision, recall, F1, ROC-AUC vs PR-AUC, and picking a threshold).

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
