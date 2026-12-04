# Day 10 / 30 of ML Foundations: Decision trees I, the best split 🌳

![Decision trees I: the best split](day10_decision_tree.png)

Day 10 starts Week 2's trees. A decision tree asks yes/no questions about one feature at a time. Today is about one thing: how it picks each question.

🔹 **The rule:** for every feature and every threshold, compute
gain = impurity(parent) − weighted impurity(children).
Take the largest gain. Then repeat inside each child.

🔹 **Why not just count errors?** Parent: 400 of each class.
- Split A: (300,100) | (100,300)
- Split B: (200,400) | (200,0)
Both leave 25% errors. Gini prefers B (0.333 vs 0.375), because it makes one child pure.

🔹 **Sort once, sweep once.** Recounting both sides for every threshold is O(n²). Sorting and keeping running counts is O(n log n). On 4,000 rows: about 800× faster, same split.

🔹 **Greedy can't see ahead.** On XOR data, the perfect first cut gains only 0.00004 in Gini, so the tree skips it. Greedy tree: 76% at depth 2, 99.8% at depth 3. The best depth-2 tree scores 100%.

🔹 **Gini vs entropy rarely matters.** On four datasets, fully grown trees were within 0.2 to 1.7 points of each other. That is within the noise of a random split.

**In today's guide:**
- ✅ Gini, entropy and misclassification error, with the worked example.
- ✅ NumPy split search, checked at 172 tree nodes against scikit-learn. The best gain matched every time.
- ✅ Why the two still pick different features at 50 of those nodes: exact ties.

**Interview takeaways:**
1. Trees need no feature scaling. Only the order of values matters.
2. Thresholds are midpoints between sorted distinct values.
3. Greedy splitting is not optimal. It misses interactions like XOR.

Full guide with the math, code and 11 interview questions: [Day 10 · Decision trees I](../notes/06_decision_tree.md)

Day 11 next: growing the full tree, stopping rules and overfitting.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
