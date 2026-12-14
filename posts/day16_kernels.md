# Day 16 / 30 of ML Foundations: Kernels and the dual 🌀

![Kernels](day16_kernels.png)

Day 15's SVM draws straight lines. Day 16 bends them, without changing the training idea.

🔹 **Lift, then cut flat.** A ring around a blob has no separating line. Add x₁² + x₂² as a feature and a flat cut works.

🔹 **The kernel trick.** Rewrite the SVM as its dual, and the data appears only as dot products. Swap xᵀz for k(x, z) = exp(−γ‖x − z‖²). That acts like infinitely many features, and none are ever computed.

🔹 **Only some points matter.** On two moons (300 points):
- 213 have α = 0. Delete them and refit: the same boundary.
- 12 sit exactly on the edge of the street
- 75 are inside it or misclassified

🔹 **γ sets the reach of each point.** Test accuracy with C = 1:
- γ = 0.001: 80.5%, almost a straight line
- γ = 1: 90.4%
- γ = 1000: 67.7%, with 100% on training data. Pure memorising.
A plain linear SVM gets 84.8%.

🔹 **The winning CV score flatters you.** Best of 30 (C, γ) pairs: 94.0% in cross-validation, 89.9% on 2,000 test points. Report the test score.

**In today's guide:**
- ✅ The dual, derived step by step, and what each α means.
- ✅ A short SMO solver in NumPy. On three datasets it finds the same support vectors as scikit-learn's SVC.
- ✅ Why unscaled data turned every point into a support vector (62.9% vs 95.8%).

**Interview takeaways:**
1. The dual needs only dot products. That is what lets kernels in.
2. Large γ overfits, small γ underfits. Tune it together with C.
3. Kernel matrices grow with n². Past tens of thousands of rows, use something else.

Full guide with the math, code and 11 interview questions: [Day 16 · Kernels and duality](../notes/09b_kernels.md)

Day 17 next: PCA, and why the SVD is the safer way to compute it.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
