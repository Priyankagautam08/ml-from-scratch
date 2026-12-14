# Day 18 / 30 of ML Foundations: PCA in practice 🔢

![PCA in practice](day18_pca_in_practice.png)

How many components should you keep? On 1,797 handwritten digits, six common rules give six answers.

🔹 **The rules disagree.**
- 80% of variance: 13 components
- parallel analysis (beats shuffled columns): 16
- eigenvalue above 1: 17
- 90%: 21 · 95%: 29 · 99%: 41
So let the job decide: cross-validate for a model, set an error limit for compression, use 2 for a plot.

🔹 **Compression works.** 21 numbers instead of 64 keep 90% of the variance, and most digits stay readable.

🔹 **It also removes noise.** Add heavy noise to each pixel (typical error 4.0). Rebuild from 15 components and the error drops to 2.66.

🔹 **Accuracy stops early.** 5-nearest neighbours gets 98.3% with 15 components and 98.6% with all 64 pixels. PCA buys speed here, not accuracy.

🔹 **Whitening can hurt.** It gives noisy components the same voice as the first ones: 98.6% falls to 94.8%.

🔹 **PCA never sees the labels.** In a built example, PC1 holds 95% of the variance and predicts the class no better than a coin flip. PC2 holds 5% and predicts it perfectly.

**In today's guide:**
- ✅ Parallel analysis in a few lines of NumPy.
- ✅ Compression, noise removal and whitening, each measured.
- ✅ How much it costs to fit PCA before the split (a little), and the pipeline that avoids it.

**Interview takeaways:**
1. High variance is not the same as useful.
2. Treat k as a hyperparameter.
3. Overlap in a 2-D plot does not mean the classes overlap.

Full guide with code and 11 interview questions: [Day 18 · PCA in practice](../notes/10b_pca_in_practice.md)

Day 19 next: neural networks, the forward pass.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
