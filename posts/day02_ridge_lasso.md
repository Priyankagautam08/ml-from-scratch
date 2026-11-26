# Day 2 / 30 of ML Foundations: Ridge vs Lasso 📉

![Ridge vs lasso](day02_ridge_lasso.png)

Yesterday I built linear regression from scratch. Today I added one term to the loss. That one term changes how the model behaves.

🔹 **Ridge (L2):** loss + λ‖β‖²
It shrinks all the weights smoothly. None of them reach zero. It's good when features are correlated and the plain least-squares fit is unstable.

🔹 **Lasso (L1):** loss + λ‖β‖₁
It pushes some weights to exactly zero, so it selects features for you.

**Why does lasso give zeros?** Look at the left panel. The L1 constraint is a diamond with sharp corners. The loss contours usually touch it at a corner, where one weight is exactly 0. The L2 constraint is a circle with no corners, so ridge shrinks the weights but never zeroes them.

**What I saw on the diabetes dataset (10 features, 75/25 split):**
- Ridge, α = 100: test R² 0.379, better than plain OLS (0.359). Shrinking helps.
- Lasso, α = 10: kept only 4 of 10 features (bmi, bp, s3, s5) with test R² 0.332.
- Ridge, at any α: 0 features dropped.

**What I did today:**
- ✅ Derived the ridge closed form (XᵀX + λI)⁻¹Xᵀy, with the bias left unpenalised.
- ✅ Wrote lasso with coordinate descent and soft thresholding in NumPy.
- ✅ Matched scikit-learn's Ridge and Lasso to about 1e-8.
- ✅ First timed drill: linear regression from a blank file in 25 minutes.

**Interview takeaways:**
1. Standardise features before using a penalty. Otherwise the penalty is unfair to features with small scales.
2. Don't penalise the intercept.
3. If you have many correlated features and want some of them selected, try Elastic Net.

Full guide with the math, code and interview Q&A: [Day 2 · Ridge & lasso](../notes/01b_ridge_lasso.md)

Day 3 tomorrow: logistic regression, and deriving the (p − y) gradient by hand.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
