# Day 11 / 30 of ML Foundations: Decision trees II, when to stop ✂️

![Decision trees II: when to stop](day11_tree_growth.png)

Day 10 chose one split. Day 11 repeats it until something says stop. Left alone, a tree splits until every leaf is pure. Then it has memorised the training data, noise included.

🔹 **Deeper fits noise.** 1,500 points, 10% of labels random. Training accuracy climbs to 99.8% at depth 15. Test accuracy peaks at 82.3% at depth 6, then falls to 78.2%.

🔹 **Noise grows the tree.** From 0% to 30% random labels, the full tree grows from 81 to 192 leaves. The pruned tree shrinks from 29 to 9, because there is less real signal to describe.

🔹 **Cost-complexity pruning:** R_α(T) = training risk + α × leaves.
Cut the "weakest link" first: the branch that saves the least risk per extra leaf. Then choose α by cross-validation.

🔹 **Four ways to stop, each tuned by 5-fold CV:**
- Full tree: 78.1%, 129 leaves
- max_depth: 81.7%, 35 leaves
- min_samples_leaf: 81.2%, 46 leaves
- Pruning: 82.4%, 20 leaves

**In today's guide:**
- ✅ The weakest-link derivation, step by step.
- ✅ NumPy tree with four stopping rules, plus pruning.
- ✅ Checked against scikit-learn: same gain at all 1,247 nodes. Heavily pruned trees identical in 30 of 30 cases.

**Interview takeaways:**
1. A full tree always reaches ~100% training accuracy. That number means nothing.
2. Prefer min_samples_leaf over min_samples_split.
3. Choose α by cross-validation, not by eye.

Full guide with the math, code and 11 interview questions: [Day 11 · Decision trees II](../notes/06b_tree_growth.md)

Day 12 next: random forests, many deep trees that vote.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
