# Day 13 / 30 of ML Foundations: Gradient boosting 🌱➕🌱

![Gradient boosting](day13_gradient_boosting.png)

A random forest averages deep trees grown independently. Gradient boosting does the opposite: it adds **small** trees **one at a time**, and each new tree fits what the model still gets wrong.

🔹 **The loop:** start with the mean. Compute the residuals. Fit a small tree to them. Add a fraction (the learning rate) of it to the model. Repeat.
For squared error, the residual y − F is exactly the negative gradient of the loss. That is why it is called *gradient* boosting: gradient descent in function space.

🔹 **Learning rate vs number of trees.** Friedman #1 data, depth-3 trees:
- rate 1.0: best test MSE 4.73 after 10 trees, then it overfits
- rate 0.3: 2.17 after 132 trees
- rate 0.1: 1.92 after 421 trees
- rate 0.03: 1.84 after 1,297 trees
Smaller steps need more trees and end lower.

🔹 **Depth sets the interactions.** Stumps (depth 1) scored 3.20: each tree sees one feature, so the model cannot build x₁·x₂. Depth 2 was best at 1.70. Depth 8 fell back to 3.71.

🔹 **Not always the winner.** With the tree count chosen on validation data:
- regression: boosting 1.95 MSE vs forest 3.78
- noisy classification (Day 12 data): boosting 87.3% vs forest 89.5%

**In today's guide:**
- ✅ The derivation: residuals as negative gradients, Newton leaf values for log loss.
- ✅ A NumPy implementation that matches scikit-learn's training predictions to 1e-13.
- ✅ How to tune the learning rate, tree count and depth together.

**Interview takeaways:**
1. Forest cuts variance; boosting cuts bias.
2. Always pick the number of trees with early stopping.
3. Halve the learning rate, roughly double the trees.

Full guide with the math, code and 11 interview questions: [Day 13 · Gradient boosting](../notes/08_gradient_boosting.md)

Day 14 next: Project 2, a tree vs a forest vs boosting on tabular data.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
