# Day 12 / 30 of ML Foundations: Random forests 🌲🌲🌲

![Random forests](day12_random_forest.png)

Day 11 showed that one deep tree memorises noise. Day 12 grows hundreds of them and averages. Two tricks make the trees different:
1. Each tree trains on a bootstrap sample (n rows drawn with replacement).
2. Each split may only pick from a few random features (√d by default).

🔹 **Why averaging works:** for B trees with variance σ² and correlation ρ,
Var(average) = ρσ² + (1 − ρ)σ²/B.
More trees shrink only the second term. Lowering ρ shrinks the first.

🔹 **Weaker trees, better forest.** 20 features, 200 trees:
- 1 feature per split: trees 67.6% alone, forest 85.8%
- 4 per split: trees 75.8%, forest 89.5%
- all 20 (plain bagging): trees 79.4%, forest 87.7%
Each tree gets better with more features, but they also get more alike.

🔹 **A free test set.** Each row is missed by ~37% of bootstrap samples (e⁻¹). Score it with only those trees. Over 20 splits: out-of-bag 89.4%, test 89.6%.

🔹 **Feature importance can lie.** Test data: two real signals plus two pure-noise features. Impurity importance gave **75%** of the credit to the continuous noise feature. Permutation importance on test data gave it nothing.

**In today's guide:**
- ✅ The variance formula and the e⁻¹ out-of-bag fact.
- ✅ A NumPy forest with OOB score and importances, as accurate as scikit-learn's on two datasets.
- ✅ When to use permutation importance instead.

**Interview takeaways:**
1. More trees never hurt; they only cost time.
2. max_features is the main knob. Tune it with the OOB score.
3. Don't trust impurity importance with mixed feature types.

Full guide with the math, code and 11 interview questions: [Day 12 · Random forests](../notes/07_random_forest.md)

Day 13 next: gradient boosting, small trees added one at a time.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
