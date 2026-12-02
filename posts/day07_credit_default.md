# Day 7 / 30 of ML Foundations: Project 1, who will default? 💳

![Project 1: credit default](day07_credit_default.png)

Day 7 puts Week 1's four models on real, messy data. 150,000 borrowers. 6.7% fall 90+ days behind within two years. Linear regression, logistic regression, kNN and naive Bayes, all written in NumPy.

🔹 **The accuracy trap.** "Nobody defaults" is 93.3% accurate. Every model scores between 90.6% and 93.7%. Accuracy says almost nothing here.

🔹 **Cleaning beat model choice.** Logistic regression on the raw columns: ROC-AUC 0.707. After cleaning: 0.856. The four models are within 0.009 of each other.

🔹 **Strange values can be signal.** 269 borrowers have late-payment counts of 96 or 98. Those are codes, not counts. 54.6% of them default. Replace the code, but keep a flag.

🔹 **Same ranking, different odds.** For its riskiest 10% of borrowers:
- Logistic regression predicts 35%. Actual: 36%.
- Naive Bayes predicts 90%. Actual: 34%.
- Linear regression gives 18.5% of borrowers a "probability" below 0.

🔹 **0.5 is not a business threshold.** At 0.5, logistic regression flags 2% of borrowers and catches 18% of defaults. At 0.1, it flags 15% and catches 63%.

**In today's guide:**
- ✅ Six data problems and a single cleaning rule: make it missing, add a flag, fill with the training median.
- ✅ Logistic regression with Newton's method, and kNN on 30,000 rows in chunks.
- ✅ Bootstrap intervals showing which differences are real.
- ✅ Each model checked against scikit-learn.

**Interview takeaways:**
1. With rare positives, report PR-AUC and recall at a review budget, not accuracy.
2. Fit fill values and scaling on training rows only.
3. Choose the threshold from costs, and that needs calibrated probabilities.

Full guide with the code, results and 11 interview questions: [Project 1 · Credit default](../notes/project1_credit_default.md)

Day 8 next: K-means, the first unsupervised algorithm.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
