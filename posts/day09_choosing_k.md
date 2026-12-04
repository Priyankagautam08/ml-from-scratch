# Day 9 / 30 of ML Foundations: Choosing k 🔢

![Choosing k](day09_choosing_k.png)

Day 9 answers the question K-means leaves open: how many clusters? Inertia cannot answer it. It always falls as k grows, and it is zero when k = n.

🔹 **The elbow works when there is one.** On 4 blobs, inertia drops to 16% at k = 4, then barely moves. On the digits data (10 classes) there is no bend at all.

🔹 **The silhouette picks k = 2 on iris, which has 3 species.** It scores 0.68 at k = 2 and 0.55 at k = 3. Two of the species overlap, so two groups really are tighter. Clusters are shapes in the data. Labels are names people chose. They need not match.

🔹 **Some data has two right answers.** Six blobs in three close pairs. Stability is 1.000 at k = 3 and 0.997 at k = 6. Both are real structure, at two scales.

🔹 **The rules disagree.** Silhouette, gap statistic and stability on four datasets:
- 4 blobs: 4, 4, 3
- iris: 2, 6–8, 2
- wine: 3, 3–4, 3
The gap statistic's answer on iris changed with the random seed (6 to 8).

**In today's guide:**
- ✅ Silhouette, gap statistic and stability, each in a few lines of NumPy.
- ✅ The silhouette code checked against scikit-learn.
- ✅ A five-step way to choose k in practice, and when to say "no clear clusters".

**Interview takeaways:**
1. Never choose k by minimising inertia.
2. Use two rules, then look at the clusters.
3. Let the use decide between close candidates.

Full guide with the math, code and 11 interview questions: [Day 9 · Choosing k](../notes/05b_choosing_k.md)

Day 10 next: decision trees, Gini and entropy.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
