# Day 15 / 30 of ML Foundations: Linear SVMs 🛣️

![Linear SVM](day15_linear_svm.png)

Week 3 starts with geometry. Many lines can separate two classes. A support vector machine picks the one with the widest empty street, and pays a price for every point inside it.

🔹 **The whole model in one line:** minimise ½‖w‖² + C · mean(max(0, 1 − y·f(x))).
The first term widens the street (its width is 2/‖w‖). The second is the hinge loss: zero once a point is safely outside.

🔹 **Most points do not matter.** In panel 1, 13 of 80 points are support vectors. Delete the other 67, keep the price per violation the same, and the line does not move.

🔹 **C sets the price of a violation.** On breast-cancer data, from C = 0.3 to 1000:
- the street shrinks from 6.74 to 0.52
- training points inside it fall from 57% to 4%
- test accuracy stays between 94.4% and 95.8%
Logistic regression also gets 95.8%. Sometimes the simple choice is enough.

🔹 **Step size: speed vs floor.** The hinge has a corner, so fixed steps keep jumping around it. Step 0.1 gets stuck 0.25% above the optimum. A shrinking step gets to 0.0005%.

🔹 **Scaling matters.** Same code, same data: 87.4% on raw columns, 95.1% standardised.

**In today's guide:**
- ✅ Why the street width is 2/‖w‖, and the subgradient by hand.
- ✅ A short NumPy SVM that reaches scikit-learn's solution, and the case where it struggles (very small C).
- ✅ Why LinearSVC and SVC give different coefficients.

**Interview takeaways:**
1. Support vectors are the points with margin ≤ 1. Nothing else shapes the line.
2. Hinge ignores easy points. Logistic loss never fully does.
3. Check whether a library sums or averages the loss before comparing C.

Full guide with the math, code and 11 interview questions: [Day 15 · Linear SVM](../notes/09_svm.md)

Day 16 next: kernels, where the straight line becomes a curve.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
