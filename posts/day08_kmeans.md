# Day 8 / 30 of ML Foundations: K-means and k-means++ 📍

![K-means and k-means++](day08_kmeans.png)

Day 8 starts unsupervised learning. No labels, just k centres and one loop:
1. Assign each point to its nearest centre.
2. Move each centre to the mean of its points.
3. Repeat until nothing moves.

🔹 **It always converges.** Neither step can raise the inertia (the sum of squared distances to the centres). There are finitely many partitions. So it stops.

🔹 **But only to a local minimum.** 25 clear, well-separated clusters, k = 25, 500 runs per start method:
- Random starting points: all 25 found in **0%** of runs
- k-means++: **14%**
- Greedy k-means++ (scikit-learn's default): **95%**

🔹 **Lloyd's algorithm cannot fix a bad start.** Random starts leave 8.9 clusters with no centre. After Lloyd, 3.6 are still empty. Two centres that start in one cluster usually stay there.

🔹 **Seeding beats restarts.** The best of n runs succeeds with probability 1 − (1 − p)ⁿ. With p = 0, no number of restarts helps. Greedy k-means++ draws 5 candidates per step and keeps the best one. That small change took one-run success from 14% to 95%.

**In today's guide:**
- ✅ Why each step lowers the objective, and why the mean is the right update.
- ✅ NumPy code for Lloyd, k-means++ and greedy k-means++.
- ✅ Same labels as scikit-learn from the same start, and the one tie where they split.

**Interview takeaways:**
1. K-means is coordinate descent on the inertia.
2. Better seeding matters more than more restarts.
3. Scaling matters, but scaling does not remove noise features.

Full guide with the math, code and 12 interview questions: [Day 8 · K-means and k-means++](../notes/05_kmeans.md)

Day 9 next: choosing k with the elbow and the silhouette.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
